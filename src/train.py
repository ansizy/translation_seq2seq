import time

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from dataset import get_dataloader
from model import TranslationModel
from tokenizer import ChineseTokenizer, EnglishTokenizer


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    total_loss = 0
    model.train()
    for inputs, targets in tqdm(dataloader, desc="Training"):
        # inputs.shape [batch_size, src_seq_len] targets.shape [batch_size, tgt_seq_len]
        encoder_inputs, targets = inputs.to(device), targets.to(device)

        decoder_inputs = targets[:, :-1]  # decoder_inputs.shape [batch_size, tgt_seq_len -1]
        decoder_targets = targets[:, 1:]

        # 前向传播
        src_pad_mask = (encoder_inputs == model.zh_embedding.padding_idx)

        tgt_mask = model.transformer.generate_square_subsequent_mask(sz=decoder_inputs.shape[1]).to(device)

        decoder_outputs = model(encoder_inputs, decoder_inputs, src_pad_mask, tgt_mask)
        # decoder_outputs.shape [batch_size, seq_len, vocab_size]

        decoder_outputs = decoder_outputs.reshape(-1, decoder_outputs.shape[-1])
        decoder_targets = decoder_targets.reshape(-1)
        loss = loss_fn(decoder_outputs, decoder_targets)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def train():
    # 1 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2 数据
    dataloader = get_dataloader(train=True)

    # 3 分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(config.MODELS_DIR / "zh_vocab.txt")
    en_tokenizer = EnglishTokenizer.from_vocab(config.MODELS_DIR / "en_vocab.txt")

    # 4 模型
    model = TranslationModel(zh_tokenizer.vocab_size, zh_tokenizer.pad_token_index,
                             en_tokenizer.vocab_size, en_tokenizer.pad_token_index).to(device)

    # 5 损失函数
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_index)

    # 6 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 7 tensorboard
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S"))

    best_loss = float("inf")
    for epoch in range(config.EPOCHS):
        print(f"epoch {epoch + 1}")
        loss = train_one_epoch(model, dataloader, loss_fn, optimizer, device)
        print(f"Loss: {loss:.4f}")

        writer.add_scalar("Loss", loss, epoch)


        # save model
        if loss < best_loss:
            best_loss = loss
            torch.save(model.state_dict(), config.MODELS_DIR / "model.pt")
            print("model saved")
    writer.close()

if __name__ == '__main__':
    train()
