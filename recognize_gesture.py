import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import cv2, pickle
import json
import numpy as np
import tensorflow as tf
# from cnn_tf import cnn_model_fn
import sqlite3
from collections import Counter, deque
# Use tf_keras (legacy Keras 2) for compatibility with models written for TF2.x
try:
    import tf_keras as tf_k
    tf.keras = tf_k
except ImportError:
    pass
from tf_keras.models import load_model
# tf.logging.set_verbosity(tf.logging.ERROR)
# classifier = tf.estimator.Estimator(model_dir="tmp/cnn_model2", model_fn=cnn_model_fn)
prediction = None
MODEL_MODE = os.getenv('SIGN_LANG_MODEL', 'asl').lower()
ASL_MODEL_PATH = "asl_mnist_model.h5"
LEGACY_MODEL_PATH = "cnn_model_keras2.h5"
ASL_LABELS_PATH = "asl_mnist_labels.json"
USE_ASL_MODEL = MODEL_MODE != 'legacy' and os.path.exists(ASL_MODEL_PATH)
model = load_model(ASL_MODEL_PATH if USE_ASL_MODEL else LEGACY_MODEL_PATH)
PREDICT_EVERY_N_FRAMES = 5
MIN_CONTOUR_AREA = 8000
MIN_CONFIDENCE = 0.65
MIN_MARGIN = 0.12
STABLE_WINDOW = 7
STABLE_MIN_VOTES = 4
STABLE_MIN_AVG_CONFIDENCE = 0.70
LETTERS_ONLY = os.getenv('SIGN_LANG_LETTERS_ONLY', '1').lower() in {'1', 'true', 'yes', 'on'} and not USE_ASL_MODEL
LETTER_CLASS_IDS = set(range(26))
ASL_AVAILABLE_CLASS_IDS = set(range(26)) - {9, 25}
PREDICTION_LABELS = {}
if USE_ASL_MODEL and os.path.exists(ASL_LABELS_PATH):
	with open(ASL_LABELS_PATH, "r", encoding="utf-8") as labels_file:
		PREDICTION_LABELS = {int(key): value for key, value in json.load(labels_file).items()}

def get_image_size():
	img = cv2.imread('gestures/0/100.jpg', 0)
	return img.shape

image_x, image_y = get_image_size()

def tf_process_image(img):
	img = cv2.resize(img, (image_x, image_y))
	img = np.array(img, dtype=np.float32)
	np_array = np.array(img)
	return np_array

def tf_predict(classifier, image):
	'''
	need help with prediction using tensorflow
	'''
	global prediction
	processed_array = tf_process_image(image)
	pred_input_fn = tf.estimator.inputs.numpy_input_fn(x={"x":processed_array}, shuffle=False)
	pred = classifier.predict(input_fn=pred_input_fn)
	prediction = next(pred)
	print(prediction)

def keras_process_image(img):
	img = cv2.resize(img, (image_x, image_y))
	img = np.array(img, dtype=np.float32)
	if USE_ASL_MODEL:
		img = img / 255.0
	img = np.reshape(img, (1, image_x, image_y, 1))
	return img

def keras_predict(model, image, letters_only=LETTERS_ONLY):
	processed = keras_process_image(image)
	pred_probab = model.predict(processed, verbose=0)[0]

	if USE_ASL_MODEL:
		filtered = np.zeros_like(pred_probab)
		for class_id in ASL_AVAILABLE_CLASS_IDS:
			if class_id < len(pred_probab):
				filtered[class_id] = pred_probab[class_id]
		pred_probab = filtered
	elif letters_only:
		filtered = np.zeros_like(pred_probab)
		for class_id in LETTER_CLASS_IDS:
			if class_id < len(pred_probab):
				filtered[class_id] = pred_probab[class_id]
		pred_probab = filtered

	top_indices = np.argsort(pred_probab)[::-1]
	pred_class = int(top_indices[0])
	confidence = float(pred_probab[pred_class])
	second_confidence = float(pred_probab[top_indices[1]]) if len(top_indices) > 1 else 0.0
	margin = confidence - second_confidence
	return confidence, pred_class, margin

def get_pred_text_from_db(pred_class):
	if pred_class in PREDICTION_LABELS:
		return PREDICTION_LABELS[pred_class]

	conn = sqlite3.connect("gesture_db.db")
	cmd = "SELECT g_name FROM gesture WHERE g_id="+str(pred_class)
	cursor = conn.execute(cmd)
	for row in cursor:
		PREDICTION_LABELS[pred_class] = row[0]
		return row[0]
	return ""

def split_sentence(text, num_of_words):
	'''
	Splits a text into group of num_of_words
	'''
	list_words = text.split(" ")
	length = len(list_words)
	splitted_sentence = []
	b_index = 0
	e_index = num_of_words
	while length > 0:
		part = ""
		for word in list_words[b_index:e_index]:
			part = part + " " + word
		splitted_sentence.append(part)
		b_index += num_of_words
		e_index += num_of_words
		length -= num_of_words
	return splitted_sentence

def put_splitted_text_in_blackboard(blackboard, splitted_text):
	y = 200
	for text in splitted_text:
		cv2.putText(blackboard, text, (4, y), cv2.FONT_HERSHEY_TRIPLEX, 2, (255, 255, 255))
		y += 50

def get_hand_hist():
	with open("hist", "rb") as f:
		hist = pickle.load(f)
	return hist

def get_contours(thresh):
	(openCV_ver,_,__) = cv2.__version__.split(".")
	if openCV_ver=='3':
		return cv2.findContours(thresh.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[1]
	elif openCV_ver=='4':
		return cv2.findContours(thresh.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[0]
	return []

def clean_threshold(thresh):
	kernel = np.ones((3, 3), np.uint8)
	thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
	thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
	return thresh

def square_pad(img):
	h, w = img.shape[:2]
	if h == 0 or w == 0:
		return img
	if w > h:
		diff = w - h
		top = diff // 2
		bottom = diff - top
		return cv2.copyMakeBorder(img, top, bottom, 0, 0, cv2.BORDER_CONSTANT, value=0)
	if h > w:
		diff = h - w
		left = diff // 2
		right = diff - left
		return cv2.copyMakeBorder(img, 0, 0, left, right, cv2.BORDER_CONSTANT, value=0)
	return img

def extract_hand_image(thresh, contour):
	x1, y1, w1, h1 = cv2.boundingRect(contour)
	margin = int(max(w1, h1) * 0.10)
	x0 = max(x1 - margin, 0)
	y0 = max(y1 - margin, 0)
	x2 = min(x1 + w1 + margin, thresh.shape[1])
	y2 = min(y1 + h1 + margin, thresh.shape[0])
	hand_img = thresh[y0:y2, x0:x2]
	hand_img = square_pad(hand_img)
	hand_img = cv2.resize(hand_img, (image_x, image_y), interpolation=cv2.INTER_AREA)
	hand_img = cv2.threshold(hand_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
	return hand_img

def stable_prediction(prediction_history):
	valid_predictions = [item for item in prediction_history if item is not None]
	if len(valid_predictions) < STABLE_MIN_VOTES:
		return "", 0.0

	class_id, votes = Counter(class_id for class_id, _ in valid_predictions).most_common(1)[0]
	if votes < STABLE_MIN_VOTES:
		return "", 0.0

	confidences = [confidence for pred_class, confidence in valid_predictions if pred_class == class_id]
	avg_confidence = sum(confidences) / len(confidences)
	if avg_confidence < STABLE_MIN_AVG_CONFIDENCE:
		return "", avg_confidence

	return get_pred_text_from_db(class_id), avg_confidence

def recognize():
	global prediction
	cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
	hist = get_hand_hist()
	x, y, w, h = 300, 100, 300, 300
	frame_count = 0
	text = ""
	raw_text = ""
	raw_confidence = 0.0
	prediction_history = deque(maxlen=STABLE_WINDOW)
	while True:
		frame_count += 1
		img = cam.read()[1]
		if img is None:
			continue
		img = cv2.flip(img, 1)
		img = cv2.resize(img, (640, 480))
		imgCrop = img[y:y+h, x:x+w]
		imgHSV = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
		dst = cv2.calcBackProject([imgHSV], [0, 1], hist, [0, 180, 0, 256], 1)
		disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(10,10))
		cv2.filter2D(dst,-1,disc,dst)
		blur = cv2.GaussianBlur(dst, (11,11), 0)
		blur = cv2.medianBlur(blur, 15)
		thresh = cv2.threshold(blur,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
		thresh = cv2.merge((thresh,thresh,thresh))
		thresh = cv2.cvtColor(thresh, cv2.COLOR_BGR2GRAY)
		thresh = thresh[y:y+h, x:x+w]
		thresh = clean_threshold(thresh)
		contours = get_contours(thresh)
		if len(contours) > 0:
			contour = max(contours, key = cv2.contourArea)
			#print(cv2.contourArea(contour))
			if cv2.contourArea(contour) > MIN_CONTOUR_AREA:
				save_img = extract_hand_image(thresh, contour)
				
				if frame_count % PREDICT_EVERY_N_FRAMES == 0:
					pred_probab, pred_class, pred_margin = keras_predict(model, save_img)
					raw_text = get_pred_text_from_db(pred_class)
					raw_confidence = pred_probab
					
					if pred_probab >= MIN_CONFIDENCE and pred_margin >= MIN_MARGIN:
						prediction_history.append((pred_class, pred_probab))
					else:
						prediction_history.append(None)

					stable_text, stable_confidence = stable_prediction(prediction_history)
					if stable_text:
						text = stable_text
						print("%s %.1f%%" % (text, stable_confidence * 100))
			else:
				prediction_history.append(None)
		else:
			prediction_history.append(None)
		blackboard = np.zeros((480, 640, 3), dtype=np.uint8)
		splitted_text = split_sentence(text, 2)
		put_splitted_text_in_blackboard(blackboard, splitted_text)
		if raw_text:
			cv2.putText(blackboard, "Candidate: %s %.0f%%" % (raw_text, raw_confidence * 100), (4, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
		cv2.putText(blackboard, "Model: %s" % ("ASL MNIST" if USE_ASL_MODEL else "Legacy"), (4, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (140, 140, 140), 2)
		#cv2.putText(blackboard, text, (30, 200), cv2.FONT_HERSHEY_TRIPLEX, 1.3, (255, 255, 255))
		cv2.rectangle(img, (x,y), (x+w, y+h), (0,255,0), 2)
		res = np.hstack((img, blackboard))
		cv2.imshow("Recognizing gesture", res)
		cv2.imshow("thresh", thresh)
		if cv2.waitKey(1) == ord('q'):
			break

	cam.release()
	cv2.destroyAllWindows()

if __name__ == "__main__":
	keras_predict(model, np.zeros((50, 50), dtype=np.uint8))
	recognize()
