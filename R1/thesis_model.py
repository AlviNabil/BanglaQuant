"""The thesis classifier, rebuilt so the saved thesis weights can be loaded into it.


The attribute names (bert, roberta, classifier, dense) must stay exactly as they are: they
decide the weight names in the checkpoint, e.g. bert.roberta.encoder.layer.0.attention.self.query.weight.

PS:
- MyRoBerta is a plain torch Module instead of RobertaPreTrainedModel (we never call from_pretrained on it).
- TextRoBERTa is built from a config instead of from_pretrained("xlm-roberta-base"). It starts with
  random weights, and loader.py then copies every weight in from the thesis checkpoint.
"""

import torch
from transformers import RobertaModel


class MyRobertaClassificationHead(torch.nn.Module):
    """Takes the <s> token's vector and passes it through dense + tanh."""

    def __init__(self, config):
        super().__init__()
        self.dense = torch.nn.Linear(
            config.hidden_size, config.hidden_size
        )  # 768 -> 768
        self.dropout = torch.nn.Dropout(
            config.hidden_dropout_prob
        )  # does nothing after model.eval()

    def forward(self, features):
        x = features[
            :, 0, :
        ]  # [batch, 100, 768] -> [batch, 768]: keep only the <s> token
        x = self.dropout(x)
        x = torch.tanh(self.dense(x))
        return self.dropout(x)


class MyRoBerta(torch.nn.Module):
    """The XLM-R encoder followed by the head above."""

    def __init__(self, config):
        super().__init__()
        self.roberta = RobertaModel(
            config
        )  # embeddings + 12 transformer layers + pooler (pooler output unused)
        self.classifier = MyRobertaClassificationHead(config)

    def forward(self, input_ids, attention_mask):
        sequence_output = self.roberta(input_ids, attention_mask=attention_mask)[
            0
        ]  # [batch, 100, 768]
        return self.classifier(sequence_output)  # [batch, 768]


class TextRoBERTa(torch.nn.Module):
    """MyRoBerta plus a final linear layer: 768 numbers -> one score per class."""

    def __init__(self, config, num_class):
        super().__init__()
        self.bert = MyRoBerta(config)
        self.classifier = torch.nn.Linear(config.hidden_size, num_class)  # 768 -> 9

    def forward(self, input_ids, attention_mask):
        return self.classifier(
            self.bert(input_ids, attention_mask)
        )  # [batch, 9] class scores (logits)
