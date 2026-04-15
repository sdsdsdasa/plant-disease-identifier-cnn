import torch
from torchvision import transforms
from PIL import Image
import gradio as gr
from datasets import load_dataset
import os
import sys
import pandas as pd
import numpy as np
import json
from datetime import datetime

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# Import model 
from src.models.cnn_model import CNNModel

# Device (CPU/GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset for class names and example images
ds = load_dataset("DScomp380/plant_village")
class_names = ds["train"].features["label"].names

# Get available model checkpoints
def get_available_models():
    checkpoints_dir = os.path.join(project_root, "checkpoints")
    models = []
    if os.path.exists(checkpoints_dir):
        for file in os.listdir(checkpoints_dir):
            if file.endswith(('.pt', '.pth')):
                models.append(file)
    return sorted(models) if models else ["best.pt"]

available_models = get_available_models()

# Global model variable
model = None

# Function to load model
def load_model(model_name):
    global model
    ckpt_path = os.path.join(project_root, "checkpoints", model_name)
    
    if not os.path.exists(ckpt_path):
        return f"Error: Model file {model_name} not found"
    
    try:
        model = CNNModel()
        checkpoint = torch.load(ckpt_path, map_location=device)
        state_dict = checkpoint["model_state_dict"]
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return f"Model '{model_name}' loaded successfully"
    except Exception as e:
        return f"Error loading model: {str(e)}"

# Load default model
if available_models:
    load_model(available_models[0])

# Inference transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Prepare example gallery
def get_example_gallery():
    examples = []
    seen_labels = set()
    ds_sample = ds["train"].shuffle(seed=42)
    
    for item in ds_sample:
        label = item["label"]
        if label not in seen_labels and len(examples) < 10:
            img = item["image"]
            examples.append((img, class_names[label]))
            seen_labels.add(label)
        if len(examples) >= 10:
            break
    
    return examples

example_gallery = get_example_gallery()

# Get training examples for a given class
def get_class_examples(predicted_class, num_examples=3):
    class_idx = class_names.index(predicted_class) if predicted_class in class_names else None
    if class_idx is None:
        return []
    
    examples = []
    ds_sample = ds["train"].shuffle(seed=42)
    for item in ds_sample:
        if item["label"] == class_idx and len(examples) < num_examples:
            examples.append(item["image"])
        if len(examples) >= num_examples:
            break
    
    return examples

# Prediction function
def predict(image, selected_model=None):
    global model
    
    if image is None:
        return None, None, None
    
    if model is None:
        return None, None, None
    
    if selected_model and selected_model in available_models:
        load_model(selected_model)
    
    img = Image.fromarray(image).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]

    probs_list = probs.cpu().tolist()

    if class_names and len(class_names) == len(probs_list):
        pairs = list(zip(class_names, probs_list))
    else:
        pairs = [(f"class_{i}", p) for i, p in enumerate(probs_list)]

    pairs = sorted(pairs, key=lambda x: x[1], reverse=True)
    top_5_pairs = pairs[:5]
    
    df = pd.DataFrame(top_5_pairs, columns=["class", "probability"])
    
    top_class = top_5_pairs[0][0]
    class_examples = get_class_examples(top_class, num_examples=3)
    
    return df, df, class_examples

# Model selection handler
def on_model_change(selected_model):
    if selected_model:
        result = load_model(selected_model)
        return result
    return "Please select a model"

# Flag prediction function
def flag_prediction(predicted_class, user_feedback, image):
    feedback_data = {
        "timestamp": datetime.now().isoformat(),
        "predicted_class": predicted_class,
        "user_feedback": user_feedback,
        "image_shape": image.shape if image is not None else None
    }
    
    feedback_dir = os.path.join(project_root, "outputs", "feedback")
    os.makedirs(feedback_dir, exist_ok=True)
    
    feedback_file = os.path.join(feedback_dir, f"feedback_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(feedback_file, 'w') as f:
        json.dump(feedback_data, f, indent=2)
    
    return "Feedback saved. Thank you for helping improve the model."

# Batch prediction function
def predict_batch(files):
    if not files:
        return "No images uploaded"
    
    results = []
    for file in files:
        if file is not None:
            try:
                img = Image.open(file.name).convert("RGB")
                img_array = np.array(img)
                df, _, _ = predict(img_array, None)
                if df is not None and len(df) > 0:
                    top_pred = df.iloc[0]["class"]
                    top_prob = df.iloc[0]["probability"]
                    filename = os.path.basename(file.name)
                    results.append(f"{filename}: {top_pred} ({top_prob:.2%})")
            except Exception as e:
                results.append(f"Error processing {file.name}: {str(e)}")
    
    return "\n".join(results) if results else "No valid images processed"

# Gradio interface 
with gr.Blocks(title="Plant Disease Identifier") as demo:
    gr.Markdown("# Plant Disease Identifier")
    gr.Markdown("Upload a plant leaf image to identify potential diseases using our CNN model.")
    
    with gr.Tabs():
        with gr.Tab("Single Image"):
            with gr.Row():
                with gr.Column(scale=1):
                    model_dropdown = gr.Dropdown(
                        choices=available_models,
                        value=available_models[0] if available_models else None,
                        label="Select Model",
                        info="Choose which trained model to use for prediction"
                    )
                    model_status = gr.Textbox(
                        label="Model Status",
                        value=f"Model '{available_models[0]}' loaded" if available_models else "No models available",
                        interactive=False
                    )
                    image_input = gr.Image(type="numpy", label="Upload Plant Leaf Image")
                    predict_btn = gr.Button("Predict", variant="primary")
                
                with gr.Column(scale=1):
                    bar_plot = gr.BarPlot(
                        x="class",
                        y="probability",
                        title="Top 5 Predictions (Histogram)",
                        label="Histogram"
                    )
                    results_table = gr.Dataframe(
                        headers=["class", "probability"],
                        label="Top 5 Predictions (Table)"
                    )
            
            gr.Markdown("### Similar Training Examples")
            example_gallery_output = gr.Gallery(
                label="Training examples from predicted class",
                show_label=True,
                columns=3,
                rows=1,
                height="auto"
            )
            
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Flag Incorrect Prediction")
                    predicted_class_input = gr.Textbox(label="Predicted Class (from table above)", placeholder="e.g., Apple___Rust")
                    feedback_input = gr.Textbox(label="What should it be?", placeholder="Enter correct class name")
                    flag_btn = gr.Button("Flag Prediction", variant="stop")
                    flag_output = gr.Textbox(label="Feedback Status", interactive=False)
        
        # Gallery Tab
        with gr.Tab("Example Gallery"):
            gr.Markdown("### Example Images")
            gr.Markdown("**Instructions:** Click on any image below to load it. Then switch to the 'Single Image' tab to see the prediction results.")
            gallery = gr.Gallery(
                value=[(ex[0], ex[1]) for ex in example_gallery],
                label="Example Images",
                show_label=True,
                elem_id="example_gallery",
                columns=3,
                rows=4,
                height="auto"
            )
        
        # Batch Processing Tab
        with gr.Tab("Batch Processing"):
            gr.Markdown("### Upload multiple images for batch prediction")
            batch_images = gr.File(
                file_count="multiple",
                file_types=["image"],
                label="Upload Multiple Images"
            )
            batch_predict_btn = gr.Button("Predict All", variant="primary")
            batch_results = gr.Textbox(
                label="Batch Results",
                lines=15,
                max_lines=30
            )
    
    # Event handlers
    model_dropdown.change(
        fn=on_model_change,
        inputs=[model_dropdown],
        outputs=[model_status]
    )
    
    predict_btn.click(
        fn=predict,
        inputs=[image_input, model_dropdown],
        outputs=[bar_plot, results_table, example_gallery_output]
    )
    
    def gallery_select(evt: gr.SelectData):
        if evt and hasattr(evt, 'index') and evt.index < len(example_gallery):
            selected_image = example_gallery[evt.index][0]
            return np.array(selected_image)
        return None
    
    gallery.select(
        fn=gallery_select,
        outputs=image_input
    )
    
    flag_btn.click(
        fn=flag_prediction,
        inputs=[predicted_class_input, feedback_input, image_input],
        outputs=flag_output
    )
    
    batch_predict_btn.click(
        fn=predict_batch,
        inputs=batch_images,
        outputs=batch_results
    )
    
    # Auto-predict when image is uploaded
    image_input.upload(
        fn=lambda img, model: predict(img, model) if img is not None else (None, None, None),
        inputs=[image_input, model_dropdown],
        outputs=[bar_plot, results_table, example_gallery_output]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
