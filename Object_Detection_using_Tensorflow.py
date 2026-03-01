import os
import numpy as np
import matplotlib.pyplot as plt
import PIL.Image, PIL.ImageFont, PIL.ImageDraw
import tensorflow as tf
import tensorflow_datasets as tfds

im_width=75
im_height=75
use_normalized_coordiates=True

# ----------------- Drawing Utilities -----------------
def draw_bounding_boxes_on_image_array(image, boxes,color=[], thickness=1, display_str_list=()):
    image_pil = PIL.Image.fromarray(image)
    rgbimg = PIL.Image.new("RGBA", image_pil.size)
    rgbimg.paste(image_pil)
    draw_bounding_boxes_on_image(rgbimg, boxes, color=color, thickness=thickness, display_str_list=display_str_list)
    return np.array(rgbimg)

def draw_bounding_boxes_on_image(image, boxes,color=[], thickness=1, display_str_list=()):
    boxes_shape = boxes.shape
    if not boxes_shape:
        return
    if len(boxes_shape) != 2 or boxes_shape[1] != 4:
        raise ValueError('Input must be of size [N,4]')
    for i in range(boxes_shape[0]):
        draw_bounding_box_on_image(image, boxes[i,0], boxes[i,1], boxes[i,2], boxes[i,3], 
                                   color[i] if i < len(color) else 'red',
                                   thickness, use_normalized_coordiates)

def draw_bounding_box_on_image(image, ymin, xmin, ymax, xmax, color='red', thickness=1, use_normalized_coordiates=True):
    draw = PIL.ImageDraw.Draw(image)
    im_width, im_height = image.size

    if use_normalized_coordiates:
        (left, right, top, bottom) = (xmin*im_width, xmax*im_width, ymin*im_height, ymax*im_height)
    else:
        (left, right, top, bottom) = (xmin, xmax, ymin, ymax)

    draw.line([(left, top), (left, bottom), (right, bottom), (right, top), (left, top)],
              width=thickness, fill=color)

# ----------------- Dataset Utilities -----------------
def dataset_to_numpy_util(training_dataset, validation_dataset, N): 
    batch_train_ds=training_dataset.unbatch().batch(N)

    if tf.executing_eagerly():
        for validation_digits, (validation_labels, validation_bboxes) in validation_dataset:
            validation_digits=validation_digits.numpy()
            validation_labels=validation_labels.numpy()
            validation_bboxes=validation_bboxes.numpy()
            break
        for training_digits, (training_labels, training_bboxes) in training_dataset:
            training_digits=training_digits.numpy()
            training_labels=training_labels.numpy()
            training_bboxes=training_bboxes.numpy()
            break
    validation_labels = np.argmax(validation_labels, axis = 1)
    training_labels = np.argmax(training_labels, axis = 1)
    return (training_digits, training_labels, training_bboxes, validation_digits, validation_labels, validation_bboxes)

MATPLOTLIB_FONT_DIR = os.path.join(os.path.dirname(plt.__file__), "mpl-data/fonts/ttf")

def create_digits_from_local_fonts(n): 
    font_labels = []
    img=PIL.Image.new('LA', (75*n, 75), color = (0,255))
    font1=PIL.ImageFont.truetype(os.path.join(MATPLOTLIB_FONT_DIR, 'DejaVuSansMono-Oblique.ttf'), 25)
    font2=PIL.ImageFont.truetype(os.path.join(MATPLOTLIB_FONT_DIR, 'STIXGeneral.ttf'), 25)
    d = PIL.ImageDraw.Draw(img)
    for i in range(n):
        font_labels.append(i%10)
        d.text((7+i*75, 0 if i<10 else -4), str(i%10), fill=(255,255), font=font1 if i <10 else font2)
    font_digits = np.array(img.getdata(), np.float32) [:,0] / 255.0
    font_digits = np.reshape(np.stack(np.split(np.reshape(font_digits, [75, 75*n]), n, axis=1), axis=0)[n, 75*75])
    return font_digits, font_labels

def display_digits_with_boxes(digits, predictions, labels, pred_bboxes, bboxes, iou, title):
    n = 10
    indexes=np.random.choice(len(predictions), size = n)
    n_digits=digits[indexes]
    n_predictions=predictions[indexes]
    n_labels=labels[indexes]
    n_iou= []
    if len(iou)>0: 
        n_iou=iou[indexes]
    if len(pred_bboxes) > 0:
        n_pred_bboxes=pred_bboxes[indexes]
    if len(bboxes) > 0:
        n_bboxes=bboxes[indexes]
    n_digits= n_digits*255.0 
    n_digits= n_digits.reshape(n, 75, 75)
    fig= plt.figure(figsize=(20,4))
    plt.title(title)
    plt.xticks([])
    plt.yticks([])
    for i in range(10):
        ax=fig.add_subplot(1,10, i+1)
        boxes_to_plot = []
        if (len(pred_bboxes) > i):
            boxes_to_plot.append(n_pred_bboxes[i])
        if (len(bboxes) > i):
            boxes_to_plot.append(n_bboxes[i])

        img_to_draw=draw_bounding_boxes_on_image_array(
            image=np.uint8(np.stack([n_digits[i]]*3, axis=-1)), 
            boxes=np.asarray(boxes_to_plot), 
            color=['red', 'green'], 
            display_str_list=["Pred", "True"]
        )

        ax.set_xlabel(n_predictions[i]) 
        ax.set_xticks([])
        ax.set_yticks([])
        if n_predictions[i] != n_labels[i]: 
            ax.xaxis.label.set_color('red')

        ax.imshow(img_to_draw)

        if len(iou) > i:
            color = "black"
            if (n_iou[i][0] < iou_threshold): 
                color = "red"
            ax.text(0.2, 0.3, "iou: %s" %(round(n_iou[i][0],2)), color=color, transform=ax.transAxes)

# ----------------- Load dataset -----------------
dataset, info = tfds.load("mnist", with_info=True, as_supervised=True)

def preprocess(image, label):
    image = tf.image.resize(image, [im_height, im_width]) / 255.0
    label = tf.one_hot(label, depth=10)
    bbox = tf.constant([0.1, 0.1, 0.9, 0.9], dtype=tf.float32)  # dummy bbox
    return image, (label, bbox)

train_data = dataset["train"].map(preprocess).batch(64).shuffle(1000)
test_data = dataset["test"].map(preprocess).batch(64)

# ----------------- Build model -----------------
inputs = tf.keras.Input(shape=(im_height, im_width, 1))

x = tf.keras.layers.Conv2D(32, (3,3), activation="relu")(inputs)
x = tf.keras.layers.MaxPooling2D()(x)
x = tf.keras.layers.Conv2D(64, (3,3), activation="relu")(x)
x = tf.keras.layers.MaxPooling2D()(x)
x = tf.keras.layers.Flatten()(x)
x = tf.keras.layers.Dense(128, activation="relu")(x)

# classification head
class_out = tf.keras.layers.Dense(10, activation="softmax", name="class_output")(x)

# bounding box head
bbox_out = tf.keras.layers.Dense(4, activation="sigmoid", name="bbox_output")(x)

model = tf.keras.Model(inputs=inputs, outputs=[class_out, bbox_out])
model.compile(
    optimizer="adam",
    loss={
        "class_output": "categorical_crossentropy",
        "bbox_output": "mse"
    },
    metrics={"class_output": "accuracy"}
)

# ----------------- Train model -----------------
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=5
)

# ----------------- Evaluate -----------------
test_digits, (test_labels, test_bboxes) = next(iter(test_data))
pred_classes, pred_bboxes = model.predict(test_digits)

pred_labels = np.argmax(pred_classes, axis=1)
true_labels = np.argmax(test_labels, axis=1)

# ----------------- IoU Calculation -----------------
def compute_iou(box1, box2):
    y1 = max(box1[0], box2[0])
    x1 = max(box1[1], box2[1])
    y2 = min(box1[2], box2[2])
    x2 = min(box1[3], box2[3])
    inter_area = max(0, y2-y1) * max(0, x2-x1)
    box1_area = (box1[2]-box1[0]) * (box1[3]-box1[1])
    box2_area = (box2[2]-box2[0]) * (box2[3]-box2[1])
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

ious = []
for i in range(len(pred_bboxes)):
    ious.append([compute_iou(pred_bboxes[i], test_bboxes[i].numpy())])
ious = np.array(ious)

# ----------------- Visualization -----------------
iou_threshold = 0.5
display_digits_with_boxes(
    digits=test_digits.numpy(),
    predictions=pred_labels,
    labels=true_labels,
    pred_bboxes=pred_bboxes,
    bboxes=test_bboxes.numpy(),
    iou=ious,
    title="Object Detection on MNIST Digits"
)
plt.show()
