import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

import config
from dataset import get_dataloader
from model import TranslationModel
from predict import predict_batch
from tokenizer import ChineseTokenizer, EnglishTokenizer


def evaluate(model, test_dataloader, device, en_tokenizer):
    predictions = []
    references = []

    for inputs, targets in tqdm(test_dataloader, desc="Evaluating"):
        inputs = inputs.to(device)
        targets = targets.tolist()

        batch_result = predict_batch(inputs, model, en_tokenizer)

        predictions.extend(batch_result)
        references.extend([[target[1:target.index(en_tokenizer.eos_token_index)]] for target in targets])

    return corpus_bleu(references, predictions)




def run_evaluate():
    # 1 device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2 词表
    zh_tokenizer = ChineseTokenizer.from_vocab(config.MODELS_DIR / "zh_vocab.txt")
    en_tokenizer = EnglishTokenizer.from_vocab(config.MODELS_DIR / "en_vocab.txt")
    print("tokenizer loaded")

    # 3 模型
    model = TranslationModel(zh_tokenizer.vocab_size, zh_tokenizer.pad_token_index,
                             en_tokenizer.vocab_size, en_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / "model.pt", map_location=device))
    print("model loaded")

    # 4 test 数据集
    test_dataloader = get_dataloader(train=False)

    # 5 评估
    bleu = evaluate(model, test_dataloader, device, en_tokenizer)
    print("评估结果")
    print(f"bleu: {bleu}")




if __name__ == '__main__':
    run_evaluate()