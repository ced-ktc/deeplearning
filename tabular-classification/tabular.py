# tabular.py
# Module PyTorch pour classification/régression tabulaire
# Conçu pour être simple, modulaire et robuste.

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _default_emb_dim(cardinality: int) -> int:
    # Règle heuristique commune pour la taille des embeddings
    return min(50, (cardinality + 1) // 2)


class TabularModel(nn.Module):
    """
    Modèle MLP pour données tabulaires avec embeddings pour variables catégorielles.

    Arguments:
        num_numeric: nombre de features numériques
        cat_cardinalities: liste des cardinalités (nombre de valeurs distinctes) pour chaque feature catégorielle
        emb_dims: optionnel, liste des tailles d'embedding correspondantes; si None, on calcule automatiquement
        hidden_dims: liste des tailles de couches cachées (ex: [200, 100])
        dropout: taux de dropout appliqué après chaque couche cachée
        use_bn: appliquer BatchNorm après chaque couche linéaire (sauf sortie)
        n_out: nombre de sorties (1 pour régression binaire/regression simple, >1 pour classification multi-classe)
    """

    def __init__(
        self,
        num_numeric: int,
        cat_cardinalities: Optional[List[int]] = None,
        emb_dims: Optional[List[int]] = None,
        hidden_dims: List[int] = [200, 100],
        dropout: float = 0.5,
        use_bn: bool = True,
        n_out: int = 1,
    ):
        super().__init__()

        self.num_numeric = num_numeric
        self.cat_cardinalities = cat_cardinalities or []
        n_cat = len(self.cat_cardinalities)

        # Embeddings
        if n_cat > 0:
            if emb_dims is None:
                emb_dims = [_default_emb_dim(c) for c in self.cat_cardinalities]
            if len(emb_dims) != n_cat:
                raise ValueError("emb_dims doit avoir la même longueur que cat_cardinalities")

            self.embeddings = nn.ModuleList(
                [nn.Embedding(card, dim) for card, dim in zip(self.cat_cardinalities, emb_dims)]
            )
            emb_out = sum(emb_dims)
        else:
            self.embeddings = None
            emb_out = 0

        input_dim = emb_out + max(0, self.num_numeric)

        # Construire le MLP
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.ReLU(inplace=True))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden

        # Couche de sortie
        self.mlp = nn.Sequential(*layers)
        self.output = nn.Linear(prev_dim, n_out)

        # Initialisations
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)

    def forward(self, x_num: Optional[torch.Tensor] = None, x_cat: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x_num: FloatTensor de forme (batch, num_numeric) ou None si pas de features numériques
        x_cat: LongTensor de forme (batch, n_cat) ou None si pas de features catégorielles
        Retour: logits (batch, n_out)
        """
        features = []

        if self.embeddings is not None:
            if x_cat is None:
                raise ValueError("Des embeddings sont définis mais x_cat est None")
            if x_cat.dim() == 1:
                # cas où une seule feature catégorielle a été fournie comme vecteur 1D
                x_cat = x_cat.unsqueeze(1)
            emb_list = []
            for i, emb in enumerate(self.embeddings):
                emb_list.append(emb(x_cat[:, i]))
            cat_feats = torch.cat(emb_list, dim=1)
            features.append(cat_feats)

        if self.num_numeric > 0:
            if x_num is None:
                raise ValueError("Des features numériques sont attendues mais x_num est None")
            features.append(x_num)

        if not features:
            raise ValueError("Au moins une des entrées x_num ou x_cat doit être fournie")

        x = torch.cat(features, dim=1)
        x = self.mlp(x)
        logits = self.output(x)
        return logits

    def predict_proba(self, x_num: Optional[torch.Tensor] = None, x_cat: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Retourne probabilités:
         - si n_out == 1 : sigmoïde (probabilité positive)
         - si n_out > 1  : softmax multi-classe
        """
        logits = self.forward(x_num, x_cat)
        if logits.shape[1] == 1:
            return torch.sigmoid(logits).squeeze(1)
        else:
            return F.softmax(logits, dim=1)

    def predict(self, x_num: Optional[torch.Tensor] = None, x_cat: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Retourne les prédictions discrètes (0/1 ou classe)
        """
        probs = self.predict_proba(x_num, x_cat)
        if probs.dim() == 1:
            return (probs >= 0.5).long()
        else:
            return torch.argmax(probs, dim=1)