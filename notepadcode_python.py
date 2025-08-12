import gradio as gr
from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoConfig
import torch
from scipy.special import softmax

MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
    
    config = AutoConfig.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)
    
except Exception as e:
    print(f"Error loading model: {e}")
    # Exit if the model can't be loaded
    exit()

# --- 2. Preprocessing Function ---
# Handles special Twitter tokens like @user and http links.
def preprocess(text):
    """Replaces @user mentions and http links in a string."""
    new_text = []
    for t in text.split(" "):
        t = '@user' if t.startswith('@') and len(t) > 1 else t
        t = 'http' if t.startswith('http') else t
        new_text.append(t)
    return " ".join(new_text)

# --- 3. Main Prediction Function for Gradio ---
def analyze_sentiment(text: str) -> dict:
    """
    Analyzes the sentiment of a given text, returning scores for each label.
    """
    # Return empty dict for empty input to clear the output
    if not text.strip():
        return {}

    # Preprocess the text
    processed_text = preprocess(text)
    
    # Tokenize the input and get model outputs using PyTorch
    encoded_input = tokenizer(processed_text, return_tensors='pt')
    
    # Perform inference without calculating gradients
    with torch.no_grad():
        output = model(**encoded_input)

    # Convert raw model outputs (logits) to probabilities using softmax
    scores = output.logits[0].numpy()
    scores = softmax(scores)
    
    # Create a dictionary of labels and their scores for Gradio's Label component
    results = {}
    for i in range(len(scores)):
        label = config.id2label[i]
        score = float(scores[i])
        results[label] = score
        
    return results

# --- 4. Gradio Interface Definition ---
# Defines the layout and functionality of the web UI.
demo = gr.Interface(
    fn=analyze_sentiment,
    inputs=gr.Textbox(
        lines=5, 
        label="Text to Analyze", 
        placeholder="Enter a tweet or any sentence here..."
    ),
    outputs=gr.Label(num_top_classes=3, label="Sentiment Scores"),
    title="Sentiment Analysis Tool ð",
    description=(
        "Enter text to predict its sentiment. This app uses the **cardiffnlp/twitter-xlm-roberta-base-sentiment** model, "
        "which is fine-tuned for analyzing tweets. The output shows the probability for each sentiment category: Positive, Neutral, and Negative."
    ),
    examples=[
        ["I am so excited for the event tonight!"],
        ["@someuser just announced a new product, but the reviews are terrible."],
        ["I guess I'll just stay home and watch a movie."],
        ["This is the best day of my life! âï¸"]
    ],
    flagging_mode="never"
)

# --- 5. Launch the App ---
if __name__ == "__main__":
    demo.launch()-co