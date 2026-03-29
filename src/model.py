import math

import torch
from torch import nn

import config

# 哈佛实现
# class PositionEncoding(nn.Module):
#     def __init__(self, d_model, max_len=500):
#         super().__init__()
#         self.d_model = d_model
#         self.max_len = max_len
#
#         pos = torch.arange(0, self.max_len, dtype=torch.float).unsqueeze(1)  # pos.shape: (max_len, 1)
#         _2i = torch.arange(0, self.d_model, step=2, dtype=torch.float)  # _2i.shape: (d_model/2,)
#         div_term = torch.pow(10000, _2i / self.d_model)
#
#         sins = torch.sin(pos / div_term)  # sins.shape: (max_len, d_model/2)
#         coss = torch.cos(pos / div_term)  # coss.shape: (max_len, d_model/2)
#
#         pe = torch.zeros(self.max_len, self.d_model, dtype=torch.float)  # pe.shape: (max_len, d_model)
#
#         pe[:, 0::2] = sins
#         pe[:, 1::2] = coss
#
#         self.register_buffer('pe', pe)
#
#     def forward(self, x):
#         seq_len = x.size(1)
#         return x + self.pe[:seq_len]

# 个人实现

class PositionEncoding(nn.Module):
    def __init__(self, max_len, dim_model):
        super().__init__()

        pe = torch.zeros([max_len, dim_model], dtype=torch.float)

        for pos in range(max_len):
            for _2i in range(0, dim_model, 2):
                pe[pos, _2i] = math.sin(pos / (10000 ** (_2i / dim_model)))
                pe[pos, _2i + 1] = math.cos(pos / (10000 ** (_2i / dim_model)))

        self.register_buffer('pe', pe)

        # for pos in range(max_len):
        #     for i in range(dim_model):
        #         if i % 2 == 0:
        #             self.pe[pos, i] = math.sin(pos / (10000 ** (i / dim_model)))
        #         else:
        #             self.pe[pos, i] = math.cos(pos / (10000 ** ((i - 1) / dim_model)))

    def forward(self, x):
        # x:embedding之后的向量
        # x.shape [batch_size, seq_len, d_model]
        seq_len = x.shape[1]
        part_pe = self.pe[0:seq_len]
        # part_pe.shape [seq_len, d_model]

        return x + part_pe


class TranslationModel(nn.Module):
    def __init__(self, vocab_size_zh, padding_index_zh, vocab_size_en, padding_index_en):
        super().__init__()
        # 嵌入层
        self.zh_embedding = nn.Embedding(num_embeddings=vocab_size_zh,
                                         embedding_dim=config.DIM_MODEL,
                                         padding_idx=padding_index_zh)

        self.en_embedding = nn.Embedding(num_embeddings=vocab_size_en,
                                         embedding_dim=config.DIM_MODEL,
                                         padding_idx=padding_index_en)

        # 位置编码
        self.position_encoding = PositionEncoding(config.MAX_SEQ_LENGTH, config.DIM_MODEL)

        # transformer
        self.transformer = nn.Transformer(d_model=config.DIM_MODEL,
                                          nhead=config.NUM_HEADS,
                                          num_encoder_layers=config.NUM_ENCODER_LAYERS,
                                          num_decoder_layers=config.NUM_DECODER_LAYERS,
                                          batch_first=True)

        self.linear = nn.Linear(in_features=config.DIM_MODEL, out_features=vocab_size_en)

    def forward(self, src, tgt, src_mask, tgt_mask):
        memory = self.encode(src, src_mask)
        outputs = self.decode(tgt, memory, tgt_mask, src_mask)
        return outputs

    def encode(self, src, src_padding_mask):
        """
        解码
        :param src: 原序列
        :param src_padding_mask: padding mask
        :return: memory
        """
        # src.shape [batch_size, seq_len]
        # src_padding_mask.shape[batch_size, seq_len]
        embed = self.zh_embedding(src)
        # embed.shape [batch_size, seq_len, d_model
        pos_embed = self.position_encoding(embed)
        # pos_embed.shape [batch_size, seq_len, d_model
        memory = self.transformer.encoder(src=pos_embed, src_key_padding_mask=src_padding_mask)
        # memory.shape [batch_size, seq_len, d_model
        return memory

    def decode(self, tgt, memory, tgt_mask, memory_pad_mask):
        """
        解码
        :param tgt: 目标序列
        :param memory: 解码器输出
        :param tgt_mask: 用于遮盖后续的mask
        :param memory_pad_mask: src_padding_mask
        :return: 结果
        """
        # tgt.shape [batch_size, seq_len]
        embed = self.en_embedding(tgt)
        # embed.shape [batch_size, seq_len, d_model]
        pos_embed = self.position_encoding(embed)
        # pos_embed.shape [batch_size, seq_len, d_model]

        outputs = self.transformer.decoder(tgt=pos_embed, memory=memory,
                                 tgt_mask=tgt_mask, memory_key_padding_mask=memory_pad_mask)
        # output.shape [batch_size, seq_len, d_model]
        outputs = self.linear(outputs)
        # output.shape [batch_size, seq_len, en_vocab_size]
        return outputs

