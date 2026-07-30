from transformers import pipeline

print("Loading AI Text Generation Model...")

generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

print("Model Loaded Successfully!\n")

prompt = input("Enter your prompt: ")

result = generator(
    prompt,
    max_new_tokens=120,
    temperature=0.6,
    top_k=40,
    top_p=0.9,
    do_sample=True,
    num_return_sequences=1,
    pad_token_id=50256
)

print("\n" + "="*60)
print("Generated Text")
print("="*60)

print(result[0]["generated_text"])