from transformers import GPT2LMHeadModel, GPT2Tokenizer
import os

# Load GPT-2
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

# Set pad token to eos token
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

# Create folder to save generated texts
os.makedirs("generated_texts", exist_ok=True)

print("Welcome to GPT-2 Text Generator!")
while True:
    input_text = input("\nEnter your prompt (or type 'exit' to quit): ")
    if input_text.lower() == "exit":
        break

    # Encode input with attention mask
    inputs = tokenizer(input_text, return_tensors="pt", padding=True)

    # Generate text
    outputs = model.generate(
        input_ids=inputs['input_ids'],
        attention_mask=inputs['attention_mask'],
        max_length=150,
        do_sample=True,
        temperature=0.7,
        top_k=50
    )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\nGenerated Text:\n", generated_text)

    # Save to file
    filename = f"generated_texts/output_{len(os.listdir('generated_texts'))+1}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"Prompt: {input_text}\n\nGenerated Text:\n{generated_text}\n")
    print(f"Saved generated text to {filename}")
