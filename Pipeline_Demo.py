from accelerate import Accelerator
from transformers import pipeline


def main():
    device = Accelerator().device

    pipe = pipeline(
        "text-generation",
        model="HuggingFaceTB/SmolLM2-360M-Instruct",
        device=device,
    )

    result = pipe("Once upon a time")
    print(result)


if __name__ == "__main__":
    main()
