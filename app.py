import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("stanford_dogs_resnet50_final.keras")

# Load class names
with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

def predict(image):
    img = image.resize((224, 224))
    x = np.array(img)
    x = np.expand_dims(x, axis=0)
    x = tf.keras.applications.resnet50.preprocess_input(x)
    preds = model.predict(x)[0]
    top_index = np.argmax(preds)
    breed = class_names[top_index]
    confidence = preds[top_index] * 100
    return f"Predicted: {breed} ({confidence:.2f}%)"

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="Dog Breed Classification AI",
    description="Upload a dog image to identify the breed"
)

demo.launch()
