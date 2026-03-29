import torch

import config
from model import TranslationModel
from tokenizer import ChineseTokenizer, EnglishTokenizer


def predict_batch(inputs, model, en_tokenizer):
    model.eval()
    with torch.no_grad():
        # encode
        src_pad_mask = (inputs == model.zh_embedding.padding_idx)
        memory = model.encode(inputs, src_pad_mask)
        # memory.shape [batch_size, seq_len, d_model]

        batch_size = inputs.shape[0]
        device = inputs.device

        # decoder
        # 解码器第一步的输入
        decoder_input = torch.full(size=[batch_size, 1], fill_value=en_tokenizer.sos_token_index, device=device)
        # decoder_input.shape [batch_size, teg_seq_len]

        # 预测结果缓存
        generated = []

        # 记录每样本是否已经生成结束符
        is_finished = torch.full(size=[batch_size], fill_value=False, device=device)

        # 自回归生成
        for i in range(config.MAX_SEQ_LENGTH):
            # 解码
            tgt_mask = model.transformer.generate_square_subsequent_mask(sz=decoder_input.shape[1]).to(device)

            decoder_output = model.decode(decoder_input, memory, tgt_mask, src_pad_mask)
            # decoder_output.shape [batch_size, teg_seq_len, en_vocab_size]

            # 保存预测结果
            next_token_index = torch.argmax(decoder_output[:,-1,:], dim=-1, keepdim=True)
            # next_token_index.shape [batch_size, 1]
            generated.append(next_token_index)

            # 更新输入  decoder_input
            decoder_input = torch.cat([decoder_input, next_token_index], dim=-1)


            # 判断是否应该结束
            is_finished = is_finished | (next_token_index.squeeze(1) == en_tokenizer.eos_token_index)

            if is_finished.all():
                break

        # 处理预测结果
        generated_tensor = torch.cat(generated, dim=1)
        # generated_tensor.shape [batch_size, seq_len]
        generated_list = generated_tensor.tolist()
        # generated_list : [[*, *, *, eos, *, *], [*, *, eos, *, *, *], [...]]

        # 去掉eos之后的token_id
        for index, sentence in enumerate(generated_list):
            if en_tokenizer.eos_token_index in sentence:
                eos_pos = sentence.index(en_tokenizer.eos_token_index)
                generated_list[index] = sentence[:eos_pos]

        # generated_list : [[*, *, *, eos], [*, *, eos], [...]]

        return generated_list




def predict(user_input, model, zh_tokenizer, en_tokenizer, device):
    # 1 处理输入
    indexes = zh_tokenizer.encode(user_input)
    input_tensor = torch.tensor([indexes], dtype=torch.long).to(device)

    # 2 预测
    result_batch = predict_batch(input_tensor, model, en_tokenizer)

    return en_tokenizer.decode(result_batch[0])



def run_predict():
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

    print("欢迎使用中英翻译模型, 请输入句子(输入 q 或 quit 退出)")
    while True:
        user_input = input("中文: ")
        if user_input in ["q", "quit"]:
            break
        if user_input == "":
            print("请输入内容")
            continue

        result = predict(user_input, model, zh_tokenizer, en_tokenizer, device)

        print(f"英文: {result}")


if __name__ == '__main__':
    run_predict()