import gradio as gr
from PIL import Image
from main import load_model, preprocess_image


def predict_gradio(image: Image.Image):
    if image is None:
        return {}
    processed_image = preprocess_image(image.convert("RGB"))
    model = load_model()
    prediction = model.predict(processed_image, verbose=0)
    prob = float(prediction[0][0])
    return {"Dog": prob, "Cat": 1.0 - prob}


demo = gr.Interface(
    fn=predict_gradio,
    inputs=gr.Image(type="pil", label="Upload a Cat or Dog Image"),
    outputs=gr.Label(num_top_classes=2, label="Prediction"),
    title="Cat vs Dog CNN Classifier",
    description="Upload an image to classify whether it is a Cat or a Dog.",
)

if __name__ == "__main__":
    demo.launch()
