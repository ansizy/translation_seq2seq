from nltk import TreebankWordTokenizer, TreebankWordDetokenizer
from tqdm import tqdm
from typing import List



class BaseTokenizer:
    unk_token = "<unk>"
    pad_token = "<pad>"
    sos_token = "<sos>"
    eos_token = "<eos>"

    def __init__(self, vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)

        self.word2index = {word: index for index, word in enumerate(vocab_list)}
        self.index2word = {index: word for index, word in enumerate(vocab_list)}

        self.unk_token_index = self.word2index[self.unk_token]
        self.pad_token_index = self.word2index[self.pad_token]
        self.sos_token_index = self.word2index[self.sos_token]
        self.eos_token_index = self.word2index[self.eos_token]

    @classmethod
    def tokenize(cls, text) -> List[str]:
        pass

    def encode(self, text, add_sos_eos=False):
        tokens = self.tokenize(text)

        if add_sos_eos:
            tokens = [self.sos_token] + tokens + [self.eos_token]

        return [self.word2index.get(token, self.unk_token_index) for token in tokens]

    @classmethod
    def build_vocab(cls, sentences, vocab_path):
        """
        创建词表并保存
        :param sentences:
        :param vocab_path:
        :return: no return value
        """
        vocab_set = set()
        for sentence in tqdm(sentences, desc="Building vocabulary"):
            vocab_set.update(cls.tokenize(sentence))

        vocab_list = [cls.pad_token, cls.unk_token, cls.sos_token, cls.eos_token] + [token for token in vocab_set if
                                                                                     token.strip() != ""]

        # 保存词表
        with open(vocab_path, "w", encoding="utf-8") as f:
            f.write("\n".join(vocab_list))

    @classmethod
    def from_vocab(cls, vocab_path):
        vocab_list = []
        with open(vocab_path, "r", encoding="utf-8") as f:
            for line in f:
                vocab_list.append(line.strip())
        return cls(vocab_list)

class ChineseTokenizer(BaseTokenizer):

    @classmethod
    def tokenize(cls, text):
        # 按字分词, 不用jieba
        return list(text)

class EnglishTokenizer(BaseTokenizer):
    tokenizer = TreebankWordTokenizer()
    detokenizer = TreebankWordDetokenizer()

    @classmethod
    def tokenize(cls, text):
        return cls.tokenizer.tokenize(text)

    def decode(self, index_list):
        token_list = [self.index2word[index] for index in index_list]
        return  self.detokenizer.detokenize(token_list)


