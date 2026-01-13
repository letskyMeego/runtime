import torch
import torch.nn as nn

class TinyMLP(nn.Module):
    def __init__(self, in_dim=16, hidden=32, out_dim=4):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

def main():
    torch.manual_seed(0)
    model = TinyMLP().eval()
    x = torch.randn(8, 16)

    torch.onnx.export(
        model, x, "tiny_mlp.onnx",
        input_names=["input"],
        output_names=["logits"],
        opset_version=13,
        do_constant_folding=True
    )
    print("Create tiny_mlp")

if __name__ == "__main__":
    main()