from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    device=0  # GPU
)

result = classifier("I am excited to become an AI Engineer")

print(result)