from accelerate import Accelerator
import torch
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
TEXT = "Once upon a time"


def main():
    device = Accelerator().device
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)

    inputs = tokenizer(TEXT, return_tensors="pt").to(device)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    print("Tokens:", tokens)
    print("Token IDs:", inputs["input_ids"][0].tolist())

    model.eval()
    with torch.inference_mode():
        input_embeddings = model.get_input_embeddings()(inputs["input_ids"])
        outputs = model(**inputs)

    print("Input embedding shape:", tuple(input_embeddings.shape))
    print("Input embeddings (first 8 dimensions):")
    print(input_embeddings[0, :, :8].cpu())

    print("Contextualized output shape:", tuple(outputs.last_hidden_state.shape))
    print("Contextualized outputs (first 8 dimensions):")
    print(outputs.last_hidden_state[0, :, :8].cpu())


if __name__ == "__main__":
    main()
