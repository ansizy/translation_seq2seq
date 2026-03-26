import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from src import config


class TranslationDataset(Dataset):
    def __init__(self, path):
        self.data = pd.read_json(path, orient='records', lines=True).to_dict(orient='records')

    def __getitem__(self, idx):
        input_tensor = torch.tensor(self.data[idx]['zh'], dtype=torch.long)
        target_tensor = torch.tensor(self.data[idx]['en'], dtype=torch.long)
        return input_tensor, target_tensor

    def __len__(self):
        return len(self.data)

def collate_fn(batch):
    # batch 二元组列表 [(input_tensor, target_tensor)]
    input_tensors = [item[0] for item in batch]
    target_tensors = [item[1] for item in batch]

    input_tensors = pad_sequence(input_tensors, batch_first=True, padding_value=0)
    target_tensors = pad_sequence(target_tensors, batch_first=True, padding_value=0)

    return input_tensors, target_tensors


def get_dataloader(train=True):

    if train:
        dataset = TranslationDataset(config.PROCESSED_DATA_DIR / "train.json")
    else:
        dataset = TranslationDataset(config.PROCESSED_DATA_DIR / "test.json")

    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=train, collate_fn=collate_fn)
    return dataloader

if __name__ == '__main__':
    train_dataloader = get_dataloader(train=True)
    test_dataloader = get_dataloader(train=False)
    print(len(train_dataloader))
    print(len(test_dataloader))

    for inputs, targets in train_dataloader:
        print(inputs.shape)
        print(targets.shape)
        break
