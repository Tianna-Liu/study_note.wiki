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

###  在NLP中，transformer给出的解决方案
1. 首先，NLP中一般是不定长的句子，在NLP中，一般用**设定输入的最大长度**，如果长度不够，则采用padding的方式进行填充。NLP中的位置关系也是很重要的特征，RNN本身是线性结构，天然会将位置信息编码进模型，CNN卷积层也会保留位置的相对信息，这些都是模型结构本身具有的特性，而transformer在模型层面显然不具备这个先天的机能。
2. 因为transformer第一层网络是multi-head self attention，self-attention 会让当前单词同句子中任意单词发生关系，然后集成到一个embedding向量里，但是当所有信息到了embedding后，**位置信息并没有被编码进去**。所以，Transformer不像RNN或CNN，必须明确的在输入端将Positon信息编码，Transformer是用位置函数来进行位置编码的，而Bert等模型则给每个单词一个Position embedding，将单词embedding和单词对应的position embedding加起来形成单词的输入embedding。
- 而对于NLP中长距离依赖问题，self-attention天然就可以解决这个问题。比RNN这种通过隐层节点依次往后传，也不需要像CNN这种通过增加网络深度来增大特征捕捉距离，attention机制，可以一步到位的做这个事情。在效率上，transformer比这两种看起来更高效些，解决方案也更简单直观些。
3. Transformer有两个版本：Transformer base和Transformer Big。两者结构其实是一样的，主要区别是包含的Transformer Block数量不同，Transformer base包含12个Block叠加，而Transformer Big则扩张一倍，包含24个Block。无疑Transformer Big在网络深度，参数量以及计算量相对Transformer base翻倍，所以是相对重的一个模型，但是效果也最好。

## 三大特征抽取器的比价
1. 结合NLP领域自身的特点，上面几个部分分别介绍了RNN／CNN／Transformer各自的特性。从以下四个方面比较这三者的
- 语义特征提取能力；
- 长距离特征捕获能力；
- 任务综合特征抽取能力；
- 并行计算能力及运行效率

### 语义特征提取能力
1. 
![image](https://user-images.githubusercontent.com/18749879/170851770-6ce6ee61-120a-4272-b567-d9d38669c0b1.png)
- 结论：从语义特征提取能力来说，目前实验支持如下结论：Transformer在这方面的能力非常显著地超过RNN和CNN（在考察语义类能力的任务WSD中，Transformer超过RNN和CNN大约4-8个绝对百分点），RNN和CNN两者能力差不太多。

### 长距离特征捕获能力
1. 
![image](https://user-images.githubusercontent.com/18749879/170851781-672b246b-81f4-4d52-b820-0e274e14e3cf.png)
- 结论：在长距离特征捕获能力方面，目前在特定的长距离特征捕获能力测试任务中（主语-谓语一致性检测，比如we……..are…），实验支持如下结论：原生CNN特征抽取器在这方面极为显著地弱于RNN和Transformer，Transformer微弱优于RNN模型(尤其在主语谓语距离小于13时)，能力由强到弱排序为Transformer>RNN>>CNN; 但在比较远的距离上（主语谓语距离大于13），RNN微弱优于Transformer，所以综合看，可以认为Transformer和RNN在这方面能力差不太多，而CNN则显著弱于前两者。
2. 那么为什么CNN在捕获长距离特征方面这么弱呢？这个我们在前文讲述CNN的时候就说过，CNN解决这个问题是靠堆积深度来获得覆盖更长的输入长度的，所以CNN在这方面的表现与卷积核能够覆盖的输入距离最大长度有关系。如果通过增大卷积核的kernel size，同时加深网络深度，以此来增加输入的长度覆盖。实验证明这能够明显提升CNN的long-range特征捕获能力。但是尽管如此，CNN在这方面仍然显著弱于RNN和Transformer。这个问题背后的原因是什么呢（因为上述主语-谓语一致性任务中，CNN的深度肯定可以覆盖13-25这个长度了，但是表现还是很弱）？其实这是一个很好的值得探索的点。
3. 对于Transformer来说，Multi-head attention的head数量严重影响NLP任务中Long-range特征捕获能力：结论是head越多越有利于捕获long-range特征。在上页PPT里写明的论文出来之前，有个工作（论文：Tran. The Importance of Being Recurrent for Modeling Hierarchical Structure）的结论和上述结论不一致：它的结论是在”主语-谓语一致性”任务上，Transformer表现是弱于LSTM的。如果综合这两篇论文，我们看似得到了相互矛盾的结论，那么到底谁是正确的呢？Why Self-attention的论文对此进行了探索，它的结论是：这个差异是由于两个论文中的实验中Transformer的超参设置不同导致的，其中尤其是multi-head的数量，对结果影响严重，而如果正确设置一些超参，那么之前Trans的论文结论是不成立的。也就是说，我们目前仍然可以维持下面结论：**在远距离特征捕获能力方面，Transformer和RNN能力相近，而CNN在这方面则显著弱于前两者**。

### 任务综合特征抽取能力
1. NLP任务很多，一般业界认为最能体现NLP综合能力的莫过于 **机器翻译**， 因为机器翻译基本上是对NLP各项处理能力综合要求最高的任务之一，要想获得高质量的翻译结果，对于两种语言的词法，句法，语义，上下文处理能力，长距离特征捕获等等更方面都需要考虑进来才行。基本很多NLP创新模型，都是从机器翻译这个应用场景提出来的。
2. 而在 机器翻译这个任务上，
![image](https://user-images.githubusercontent.com/18749879/170851894-b37d8f40-d5d5-4517-8606-3a9d84b15d42.png)
- 结论：先给出一个机器翻译任务方面的证据，仍然是why Self attention论文的结论，对比实验结果数据参考上图。在两个机器翻译任务中，可以看到，翻译质量指标BLEU证明了如下结论：Transformer综合能力要明显强于RNN和CNN（你要知道，技术发展到现在阶段，BLEU绝对值提升1个点是很难的事情），而RNN和CNN看上去表现基本相当，貌似CNN表现略好一些。
- 你可能觉得一个论文的结论不太能说明问题，那么我再给出一个证据，不过这个证据只对比了Transformer和RNN，没带CNN玩，不过关于说服力我相信你不会质疑，实验对比数据如下：
![image](https://user-images.githubusercontent.com/18749879/170851907-bf7bb5be-8eb7-40ee-bddf-c787014d288b.png)
上面是GPT论文的实验结论，在8个不同的NLP任务上，在其它条件相同的情况下，只是把特征抽取器从Transformer换成LSTM，平均下来8个任务得分掉了5个点以上。这具备足够说服力吗？
3. 最终结论：从综合特征抽取能力角度衡量，Transformer显著强于RNN和CNN，而RNN和CNN的表现差不太多，如果一定要在这两者之间比较的话，通常CNN的表现要稍微好于RNN的效果。
4. 当然，需要强调一点，本部分所说的RNN和CNN指的是原生的RNN和CNN模型，就是说你可以在经典的结构上增加attention，堆叠层次等各种改进，但是不包含对本身结构特别大的变动，就是说支持整容，但是不支持变性。这里说的原生版本指的是整容版本，我知道你肯定很关心有没有变性版本的RNN和CNN，我负责任地跟你说，有。你想知道它变性之后是啥样子？等会你就看到了，有它们的照片给你。

### 并行计算能力及运算效率
1. 结论：可以认为并行计算能力由高到低排序如下：Transformer和CNN差不多，都远远远远强于RNN。
- RNN在并行计算方面有严重缺陷，这是它本身的序列依赖特性导致的，所谓成也萧何败也萧何，它的这个线形序列依赖性非常符合解决NLP任务，这也是为何RNN一引入到NLP就很快流行起来的原因，但是也正是这个线形序列依赖特性，导致它在并行计算方面要想获得质的飞跃，看起来困难重重，近乎是不太可能完成的任务。
- 而对于CNN和Transformer来说，因为它们不存在网络中间状态不同时间步输入的依赖关系，所以可以非常方便及自由地做并行计算改造，这个也好理解。
2. 可能大家的直观印象是Transformer比较重，比较复杂，计算效率比较低，事实是这样的吗？
![image](https://user-images.githubusercontent.com/18749879/170852038-369d40e9-7bdd-498b-b436-45c6568e085f.png)
上图列出了单层的Self attention／RNN／CNN的计算效率，首先要注意：上面列的是Self attention， 不是Transformer的Block，因为Transformer Block里其实包含了好几层，而不是单层。我们先说self attention，等会说Transformer Block的计算量。
3. 从上图可以看出，如果是self attention/CNN/RNN单层比较计算量的话，三者都包含一个平方项，区别主要是：
- self attention的平方项是句子长度，因为每一个单词都需要和任意一个单词发生关系来计算attention，所以包含一个n的平方项。
- 而RNN和CNN的平方项则是embedding size。
- 那么既然都包含平方项，怎么比较三个模型单层的计算量呢？首先容易看出：**CNN计算量是大于RNN的**（CNN有个kernel size需要考虑），那么self attention如何与其它两者比较呢。可以这么考虑：如果句子平均长度n大于embedding size，那么意味着Self attention的计算量要大于RNN和CNN；而如果反过来，**就是说如果embedding size大于句子平均长度，那么明显RNN和CNN的计算量要大于self attention操作**。而事实上是怎样？我们可以想一想，一般正常的句子长度，平均起来也就几十个单词吧。而当前常用的embedding size从128到512都常见，所以在大多数任务里面其实self attention计算效率是要高于RNN和CNN的。
4. 如果考虑transformer的计算效率，不等同于 self-attention的计算效率的话，那该怎么比较呢？
- 首先，transformer有很多层，其中的skip connection后的Add操作及LayerNorm操作不太耗费计算量，我先把它忽略掉，后面的FFN操作（前馈神经网络）相对比较耗时，它的时间复杂度应该是n乘以d的平方。
- 所以如果**把Transformer Block多层当作一个整体**和RNN及CNN单层对比的话，Transformer Block计算量肯定是要多于RNN和CNN的，因为它本身也包含一个n乘以d的平方，上面列出的self attention的时间复杂度就是多出来的计算量。这么说起来，单个Transformer Block计算量大于单层RNN和CNN，没毛病。
- 上面考虑的是三者单层的计算量，可以看出结论是：Transformer Block >CNN >RNN。如果是考虑不同的具体模型，会与模型的网络层深有很大关系，另外还有常见的attention操作，所以问题会比较复杂，这里不具体讨论了。
- 说完非并行情况的三者单层计算量，再说回并行计算的问题。很明显，**对于Transformer和CNN来说，那个句子长度n是可以通过并行计算消掉的**，而RNN因为序列依赖的问题，那个n就消不掉，所以很明显，把并行计算能力考虑进来，RNN消不掉的那个n就很要命。这只是理论分析，实际中三者计算效率到底如何呢？我们给出一些三者计算效率对比的实验结论
5. 论文“Convolutional Sequence to Sequence Learning”比较了ConvS2S与RNN的计算效率，**证明了跟RNN相比，CNN明显速度具有优势**，在训练和在线推理方面，CNN比RNN快9.3倍到21倍。论文“Dissecting Contextual Word Embeddings: Architecture and Representation”提到了Transformer和CNN训练速度比双向LSTM快3到5倍。论文“The Best of Both Worlds: Combining Recent Advances in Neural Machine Translation”给出了RNN／CNN／Transformer速度对比实验，结论是：Transformer Base速度最快；CNN速度次之，但是比Transformer Base比慢了将近一倍；Transformer Big速度再次，主要因为它的参数量最大，而吊在车尾最慢的是RNN结构。
6. 最终结论：总而言之，关于三者速度对比方面，目前的主流经验结论基本如上所述：Transformer Base最快，CNN次之，再次Transformer Big，最慢的是RNN。RNN比前两者慢了3倍到几十倍之间。

### 综合排名
1. 单从任务综合效果方面来说，Transformer明显优于CNN，CNN略微优于RNN。速度方面Transformer和CNN明显占优，RNN在这方面劣势非常明显。这两者再综合起来，如果我给的排序结果是Transformer>CNN>RNN。
2. 从速度和效果折衷的角度看，对于工业界实用化应用，我的感觉在特征抽取器选择方面配置Transformer base是个较好的选择。

## 向transformer靠拢
### RNN，CNN向transformer靠拢的思路
1. 上文提到了，Transformer的效果相对原生RNN和CNN来说有比较明显的优势，那么是否意味着我们可以放弃RNN和CNN了呢？事实倒也并未如此。我们聪明的科研人员想到了一个巧妙的改造方法，我把它叫做“寄居蟹”策略（就是上文说的“变性”的一种带有海洋文明气息的文雅说法）。什么意思呢？我们知道Transformer Block其实不是只有一个构件，而是由multi-head attention/skip connection/Layer Norm/Feed forward network等几个构件组成的一个小系统，如果我们把RNN或者CNN塞到Transformer Block里会发生什么事情呢？这就是寄居蟹策略的基本思路。
2. 将RNN塞到transformer中：
![image](https://user-images.githubusercontent.com/18749879/170852355-a83d5a06-9ade-4b75-8896-0bdc39b69f3b.png)
3. 将CNN塞到transformer中：
![image](https://user-images.githubusercontent.com/18749879/170852370-e54b9966-8a2d-4471-ab10-3ff65166bdd1.png)
4. 寄居蟹的思路：其实很简单，参考上面两张PPT，简而言之，大的方向就是把self attention 模块用双向RNN或者CNN替换掉，Transformer Block的其它构件依然健在。当然这只是说明一个大方向，具体的策略可能有些差异，但是基本思想八九不离十。

### 寄居蟹后的 RNN、CNN效果
1. 那么如果RNN和CNN采取这种寄居策略，效果如何呢？他们还爬的动吗？其实这种改造方法有奇效，能够极大提升RNN和CNN的效果。而且目前来看，RNN或者CNN想要赶上Transformer的效果，可能还真只有这个办法了。
![image](https://user-images.githubusercontent.com/18749879/170852644-a5dc8f49-3141-47fe-9610-6a98d3ce0433.png)
- 我们看看RNN寄居到Transformer后，效果是如何的。上图展示了对原生RNN不断进行整容手术，逐步加入Transformer的各个构件后的效果。我们从上面的逐步变身过程可以看到，原生RNN的效果在不断稳定提升。但是与土生土长的Transformer相比，性能仍然有差距。
2. CNN采用寄居蟹思想集成到 transformer中：
![image](https://user-images.githubusercontent.com/18749879/170852776-12a47b2a-34e2-4c6d-8036-67494378a854.png)
- 类似的，上图展示了对CNN进行不断改造的过程以及其对应效果。同样的，性能也有不同幅度的提升。但是也与土家Transformer性能存在一些差距。

### transformer效果为什么这么好？
1. 这说明Transformer之所以能够效果这么好，不仅仅multi-head attention在发生作用，而是几乎所有构件都在共同发挥作用，是一个小小的系统工程。
2. 但是从上面结果看，变性版本CNN好像距离Transformer真身性能还是比不上，有些数据集合差距甚至还很大，那么是否意味着这条路也未必走的通呢？Lightweight convolution和Dynamic convolutions给人们带来一丝曙光，在论文“Pay Less Attention With LightweightI and Dynamic Convolutions”里提出了上面两种方法，效果方面基本能够和Transformer真身相当。那它做了什么能够达成这一点呢？也是寄居策略。就是用Lightweight convolution和Dynamic convolutions替换掉Transformer中的Multi-head attention模块，其它构件复用了Transformer的东西。和原生CNN的最主要区别是采用了Depth-wise separable CNN以及softmax-normalization等优化的CNN模型。
3. 而这又说明了什么呢？我觉得这说明了一点：RNN和CNN的大的出路在于寄生到Transformer Block里，这个原则没问题，看起来也是他俩的唯一出路。但是，要想效果足够好，在塞进去的RNN和CNN上值得花些功夫，需要一些新型的RNN和CNN模型，以此来配合Transformer的其它构件，共同发挥作用。如果走这条路，那么RNN和CNN翻身的一天也许还会到来。
4. 尽管如此，我觉得RNN这条路仍然不好走，为什么呢，你要记得RNN并行计算能力差这个天生缺陷，即使把它塞到Transformer Block里，别说现在效果还不行，就算哪天真改出了一个效果好的，但是因为它的并行能力，会整体拖慢Transformer的运行效率。所以我综合判断RNN这条路将来也走不太通。

