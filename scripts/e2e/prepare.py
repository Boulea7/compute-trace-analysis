"""Downloads the public datasets and weights, so no capture includes a download."""

import pathlib
import sys
import urllib.request

data = pathlib.Path(sys.argv[1])
data.mkdir(parents=True, exist_ok=True)
text = data / "shakespeare.txt"
if not text.exists():
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        text,
    )
import torchvision  # noqa: E402

torchvision.datasets.CIFAR10(str(data), train=True, download=True)
import transformers  # noqa: E402

if not (data / "gpt2" / "config.json").exists():
    transformers.GPT2TokenizerFast.from_pretrained("gpt2").save_pretrained(data / "gpt2")
    transformers.GPT2LMHeadModel.from_pretrained("gpt2").save_pretrained(data / "gpt2")
print("data ready")
