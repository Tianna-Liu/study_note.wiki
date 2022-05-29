## 白衣骑士Transformer：盖世英雄站上舞台
### transformer 的一些简单介绍
1. transformer的一些简要介绍：因为transformer出世的时候，真的是太火了
- Transformer是谷歌在17年做机器翻译任务的“Attention is all you need”的论文中提出的，引起了相当大的反响。 每一位从事NLP研发的同仁都应该透彻搞明白Transformer，它的重要性毫无疑问，尤其是你在看完我这篇文章之后，我相信你的紧迫感会更迫切，我就是这么一位善于制造焦虑的能手。不过这里没打算重点介绍它，想要入门Transformer的可以参考以下三篇文章：一个是Jay Alammar可视化地介绍Transformer的博客文章[The Illustrated Transformer](https://link.zhihu.com/?target=https%3A//jalammar.github.io/illustrated-transformer/%22+%5Ct+%22_blank) ，非常容易理解整个机制，建议先从这篇看起， [这是中文翻译版本](https://zhuanlan.zhihu.com/p/54356280)；第二篇是 Calvo的博客：[Dissecting BERT Part 1: The Encoder](https://link.zhihu.com/?target=https%3A//medium.com/dissecting-bert/dissecting-bert-part-1-d3c3d495cdb3) ，尽管说是解析Bert，但是因为Bert的Encoder就是Transformer，所以其实它是在解析Transformer，里面举的例子很好；再然后可以进阶一下，参考哈佛大学NLP研究组写的“[The Annotated Transformer.](https://link.zhihu.com/?target=http%3A//nlp.seas.harvard.edu/2018/04/03/attention.html) ”，代码原理双管齐下，讲得也很清楚。
- 在NLP领域，一般说的transformer，指的都是Encoder模块，而论文中完整的transformer还包括用于机器翻译的Decoder模块。因为Encoder部分目的比较单纯，就是从原始句子中提取特征，而Decoder部分则功能相对比较多，除了特征提取功能外，还包含语言模型功能，以及用attention机制表达的翻译模型功能。所以这里请注意，避免后续理解概念产生混淆。

2. 本文所指的 transformer 结构
- 本文所指的transformer：
![image](https://user-images.githubusercontent.com/18749879/170849807-fef3597c-8429-4fd5-9944-be5bd614e7c0.png)
上图中红框部分，而论文中所指的transformer为篮筐部分
- 上图中，每一个transformer中的Encoder部分（不是上图一个一个的标为encoder的模块，而是红框内的整体，上图来自The Illustrated Transformer，Jay Alammar把每个Block称为Encoder不太符合常规叫法），是由若干个相同的Transformer Block堆叠成的，而每个transformer-block结构如下：
![image](https://user-images.githubusercontent.com/18749879/170849845-7ee4cd7c-867c-4014-ac98-6fd734a42da4.png)
