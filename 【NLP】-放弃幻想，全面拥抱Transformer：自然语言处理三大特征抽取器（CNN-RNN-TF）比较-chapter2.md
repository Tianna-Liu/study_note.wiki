（接上篇）

## 偏师之将CNN：刺激战场绝地求生

1. CNN 在NLP早期的应用：
![image](https://user-images.githubusercontent.com/18749879/169691428-b1a23945-aad5-42dd-a595-d6a046b38978.png)
输入的字或者词用word-emb 表示，这样一维的文本信息输入就转化为了两维的输入结构，假如输入X中包含n字符，每个字符的word-emb 表示维度为d，那么输入就是d*n的二维向量。
  - 卷积层的本质：特征抽取，可以设定超参F来制定卷积层包含多少个卷积核（Filter）。对于某个filter来说，可以想象有一个d*k大小的移动窗口从输入矩阵的第一个字开始不断往后移动，其中k是Filter指定的窗口大小，d是Word Embedding长度。对于某个时刻的窗口，通过神经网络的非线性变换，将这个窗口内的输入值转换为某个特征值，随着窗口不断往后移动，这个Filter对应的特征值不断产生，形成这个Filter的特征向量。这就是卷积核抽取特征的过程。卷积层内每个Filter都如此操作，就形成了不同的特征序列。
  - pooling层：对Filter的特征进行降维操作，形成最终的特征。一般在Pooling层之后连接全联接层神经网络，形成最后的分类过程。激活函数使用softmax或者sigmoid等
  - 上述这个结构，基本就是早期CNN在NLP中，用来解决句子分类任务的基本模型。当然CNN最大的应用场景还是图像领域。
2. CNN同RNN相比，在NLP领域的优缺点
- 从上述怀旧版的CNN模型可以看出：关键在于卷积核覆盖的那个滑动窗口，CNN这个大小为k的滑动窗口捕获的是单词的k-gram片段特征，而k决定了能捕获特征的最远距离

2.1 CNN 捕获远距离特征
- 单层卷积层无法捕获远距离特征；比如：滑动窗口k最大为2，而远距离特征为5，单层的CNN无论如何都是无法捕获这么远距离的特征的，除非把窗口做到5；卷积核大小的变大，也将失去捕捉片段特征这一优势
- 想要捕获长距离的特征：有两种典型的方法：一种，可以通过跳一跳的方式，来跳着覆盖，这就是 Dilated-CNN的思想
- 另一种，则是将CNN做深：
![image](https://user-images.githubusercontent.com/18749879/169692151-471d26e6-6d6e-4c7b-9ac2-e5d49d1fd360.png)
- 上面两种典型的方法都是解决CNN长距离特征捕捉能力的方法：但是，Dilated CNN偏技巧一些，而且叠加卷积层时超参如何设置有些学问，因为连续跳接可能会错过一些特征组合，所以需要精心调节参数搭配，保证所有可能组合都被覆盖到。相对而言，**把CNN作深**是主流发展方向
- 但是，在很长一段时间内，人们发现，在NLP领域，CNN做NLP问题就是做不深，做到2到3层卷积层就做不上去了，网络更深对任务效果没什么帮助。目前看来，还是深层网络参数优化手段不足导致的这个问题，而不是层深没有用。后来Resnet等图像领域的新技术出现后，很自然地，人们会考虑把Skip Connection及各种Norm等参数优化技术引入，这才能慢慢把CNN的网络深度做起来。

2.2 CNN 位置信息的丢失
- 上面说的是Kim版本CNN的第一个问题，无法捕获远距离特征的问题，以及后面科研人员提出的主要解决方案。回头看Kim版本CNN还有一个问题，就是那个Max Pooling层，这块其实与CNN能否保持输入句子中单词的位置信息有关系。
- RNN因为是线性序列结构，所以很自然它天然就会把位置信息编码进去；那么，CNN是否能够保留原始输入的相对位置信息呢？我们前面说过对于NLP问题来说，位置信息是很有用的。
- 其实CNN的卷积核是能保留特征之间的相对位置的，道理很简单，滑动窗口从左到右滑动，捕获到的特征也是如此顺序排列，所以它在结构上已经记录了相对位置信息了。但是如果卷积层后面立即接上Pooling层的话，Max Pooling的操作逻辑是：从一个卷积核获得的特征向量里只选中并保留最强的那一个特征，所以到了Pooling层，**位置信息就被扔掉了**，这在NLP里其实是有信息损失的。所以在NLP领域里，目前CNN的一个发展趋势是抛弃Pooling层，靠全卷积层来叠加网络深度，这背后是有原因的（当然图像领域也是这个趋势）。

2.3 目前NLP领域，CNN的结构：
![image](https://user-images.githubusercontent.com/18749879/169692455-b9d62348-c9e7-4bfa-93d4-bf0ac21af36a.png)
- 上图展示了在NLP领域能够施展身手的摩登CNN的主体结构，通常由1-D卷积层来叠加深度，使用Skip Connection来辅助优化，也可以引入Dilated CNN等手段。比如ConvS2S主体就是上图所示结构，Encoder包含 15个卷积层，卷积核kernel size=3，覆盖输入长度为25。当然对于ConvS2S来说，卷积核里引入GLU门控非线性函数也有重要帮助，限于篇幅，这里不展开说了，GLU貌似是NLP里CNN模型必备的构件，值得掌握。再比如TCN（论文：An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling），集成了几项技术：利用Dilated CNN拓展单层卷积层的输入覆盖长度，利用全卷积层堆叠层深，使用Skip Connection辅助优化，引入Casual CNN让网络结构看不到T时间步后的数据。不过TCN的实验做得有两个明显问题：一个问题是任务除了语言模型外都不是典型的NLP任务，而是合成数据任务，所以论文结论很难直接说就适合NLP领域；另外一点，它用来进行效果比较的对比方法，没有用当时效果很好的模型来对比，比较基准低。所以TCN的模型效果说服力不太够。其实它该引入的元素也基本引入了，实验说服力不够，我觉得可能是它命中缺GLU吧。
- 除此外，简单谈一下CNN的位置编码问题和并行计算能力问题。上面说了，CNN的**卷积层其实是保留了相对位置信息的**，只要你在设计模型的时候别手贱，中间层不要随手瞎插入Pooling层，问题就不大，不专门在输入部分对position进行编码也行。但是也可以类似ConvS2S那样，专门在输入部分给每个单词增加一个position embedding，将单词的position embedding和词向量embedding叠加起来形成单词输入，这样也可以，也是常规做法。
- 至于CNN的并行计算能力，那是非常强的，这其实很好理解。我们考虑单层卷积层，首先对于某个卷积核来说，每个滑动窗口位置之间没有依赖关系，所以完全可以并行计算；另外，不同的卷积核之间也没什么相互影响，所以也可以并行计算。CNN的并行度是非常自由也非常高的，这是CNN的一个非常好的优点。

3. CNN在NLP领域的应用前景
- CNN的进化方向，如果千言万语一句话归纳的话，那就是：想方设法把CNN的深度做起来，随着深度的增加，很多看似无关的问题就随之解决了。

## 白衣骑士Transformer：盖世英雄站上舞台
1. transformer的一些简要介绍：因为transformer出世的时候，真的是太火了
- Transformer是谷歌在17年做机器翻译任务的“Attention is all you need”的论文中提出的，引起了相当大的反响。 每一位从事NLP研发的同仁都应该透彻搞明白Transformer，它的重要性毫无疑问，尤其是你在看完我这篇文章之后，我相信你的紧迫感会更迫切，我就是这么一位善于制造焦虑的能手。不过这里没打算重点介绍它，想要入门Transformer的可以参考以下三篇文章：一个是Jay Alammar可视化地介绍Transformer的博客文章[The Illustrated Transformer](https://link.zhihu.com/?target=https%3A//jalammar.github.io/illustrated-transformer/%22+%5Ct+%22_blank) ，非常容易理解整个机制，建议先从这篇看起， [这是中文翻译版本](https://zhuanlan.zhihu.com/p/54356280)；第二篇是 Calvo的博客：[Dissecting BERT Part 1: The Encoder](https://link.zhihu.com/?target=https%3A//medium.com/dissecting-bert/dissecting-bert-part-1-d3c3d495cdb3) ，尽管说是解析Bert，但是因为Bert的Encoder就是Transformer，所以其实它是在解析Transformer，里面举的例子很好；再然后可以进阶一下，参考哈佛大学NLP研究组写的“[The Annotated Transformer.](https://link.zhihu.com/?target=http%3A//nlp.seas.harvard.edu/2018/04/03/attention.html) ”，代码原理双管齐下，讲得也很清楚。
- 在NLP领域，一般说的transformer，指的都是Encoder模块，而论文中完整的transformer还包括用于机器翻译的Decoder模块。因为Encoder部分目的比较单纯，就是从原始句子中提取特征，而Decoder部分则功能相对比较多，除了特征提取功能外，还包含语言模型功能，以及用attention机制表达的翻译模型功能。所以这里请注意，避免后续理解概念产生混淆。