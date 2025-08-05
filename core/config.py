import os
from models.gnn_att import GNN
from models.gpt_query import GPTQE, GPTConfig
import numpy as np
import torch
from core.topology import *
from core.common import *

class TrainingConfig:
    def __init__(self, name: str, device: QuantumDevice, model_type: str, seq_len: int, train_size: int, sampling_size: int, eval_temperature=0.005):
        self.name = name
        self.device = device
        self.model_type = model_type
        self.seq_len = seq_len
        self.train_size = train_size
        self.sampling_size = sampling_size

        self.eval_temperature = eval_temperature

        self.opt = None
        self.losses = []
        self.predicted_energies = []
        self.true_energies = []
        self.circuit_depths = []

    def load(self, load_existing=False, path=None):
        if load_existing is False:
            if self.model_type == "gpt":
                self.generator = GPTQE(self.device, GPTConfig(
                    block_size=self.seq_len + 1,
                    dropout=0.2,
                    bias=False,
                )).to("cuda")

            elif self.model_type == "gnn":
                self.generator = GNN(self.device,
                    node_feat_dim=0,
                    edge_feat_dim=0,
                    hidden_dim=128,
                )

            self.opt = self.generator.configure_optimizers(
                weight_decay=0.01, learning_rate=5e-5, betas=(0.9, 0.999), device_type="cuda"
            )
        else:
            if not os.path.exists(f"./{path}/model.pt"):
                raise FileNotFoundError(f"Path {path} does not exist")

            self.generator = torch.load(f"./{path}/model.pt", map_location="cuda", weights_only=False)
            self.generator.device = self.device

            self.opt = torch.load(f"./{path}/opt.pt", map_location="cuda", weights_only=False)
            self.losses = np.load(f"./{path}/losses.npy").tolist()
            self.predicted_energies = np.load(f"./{path}/predicted_energies.npy").tolist()
            self.true_energies = np.load(f"./{path}/true_energies.npy").tolist()
            # self.circuit_depths = np.load(f"./{RESULTS_DIR}/{path}/{self.name}/circuit_depths.npy").tolist()

            print(f"===== LOADED MODEL FROM {path}/{self.name} =====")

    def unload(self):
        del self.generator
        del self.opt

    def to_dict(self):
        return {
            "name": self.name,
            "device": self.device.to_dict(),
            "seq_len": self.seq_len,
            "train_size": self.train_size,
            "sampling_size": self.sampling_size,
            "eval_temperature": self.eval_temperature,
        }