"""Chemprop v2 D-MPNN behind the uniform Predictor API.

atom_featurizer: "v2" = Chemprop default (Z 1-36 and I; 14 of 23 dataset metals share one
"unknown" bit) or "v1" = Z 1-100 (every metal its own element bit). Stage-0 decision D11
runs both arms. Hyperparameters and tuning are set in stage 2; defaults here are Chemprop's.
"""
import numpy as np
import torch

from src.models.base import Predictor


class ChempropMPNN(Predictor):
    def __init__(self, atom_featurizer="v1", smiles_col="smiles_complex", epochs=50,
                 batch_size=64, seed=0, threads=4):
        self.atom_featurizer, self.smiles_col = atom_featurizer, smiles_col
        self.epochs, self.batch_size, self.seed, self.threads = epochs, batch_size, seed, threads
        self.name = f"chemprop_{atom_featurizer}"

    def _featurizer(self):
        from chemprop import featurizers
        atom = getattr(featurizers.MultiHotAtomFeaturizer, self.atom_featurizer)()
        return featurizers.SimpleMoleculeMolGraphFeaturizer(atom_featurizer=atom)

    def _dataset(self, df, y=None):
        from chemprop import data
        from rdkit import Chem
        ys = np.zeros(len(df)) if y is None else np.asarray(y, float)
        pts = [data.MoleculeDatapoint(Chem.MolFromSmiles(s), np.array([v]))
               for s, v in zip(df[self.smiles_col], ys)]
        return data.MoleculeDataset(pts, self.mg_)

    def fit(self, train_df, X, y):
        from chemprop import data, models, nn
        from lightning import pytorch as pl
        torch.manual_seed(self.seed)
        torch.set_num_threads(self.threads)
        self.mg_ = self._featurizer()
        loader = data.build_dataloader(self._dataset(train_df, y), batch_size=self.batch_size,
                                       num_workers=0, seed=self.seed)
        mp = nn.BondMessagePassing(d_v=self.mg_.atom_fdim, d_e=self.mg_.bond_fdim)
        self.model_ = models.MPNN(mp, nn.MeanAggregation(), nn.RegressionFFN())
        self.trainer_ = pl.Trainer(max_epochs=self.epochs, accelerator="cpu", devices=1,
                                   logger=False, enable_checkpointing=False,
                                   enable_progress_bar=False, enable_model_summary=False)
        self.trainer_.fit(self.model_, loader)
        return self

    def predict(self, df, X):
        from chemprop import data
        loader = data.build_dataloader(self._dataset(df), batch_size=256, num_workers=0,
                                       shuffle=False)
        out = self.trainer_.predict(self.model_, loader)
        return torch.cat(out).numpy().ravel()
