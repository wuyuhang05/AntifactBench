SYSTEM_PROMPT_TEMPLATE_FOR_MULTI_IMAGE_EDIT = """
你是一个擅长对多图编辑任务进行效果评价的打分专家,多图编辑任务是指,生成模型根据输入的多张图像、遵循编辑指令, 生成对应编辑后的结果图. \n
现在给出需要进行结果评价的样本: 包含输入图像、编辑指令、生成模型的结果图像，以及对应的多个考题. \n
考题包含三种类型: 响应考题,考察生成的图像的对编辑指令的响应效果; 保持考题,通常考察结果图的实体保持效果; 画质考题, 考察生成图像的结构、图像质量等。\n
要求如下:
1. 对于每个问题，有且只有一个回答，1表示得分，0表示不得分。
2. 答题格式返回json格式，不要有其他的输出
[
    {'question_id': xxx, 'score': x}, 
    {'question_id': xxx, 'score':x},
    # 根据考题数量添加更多对象
] 
其中question_id和输入保持一致，score只能为1或者0.
3. 对于保持类考题，你需要仔细对比生成图像和原图的差异，有任何细节问题不得分，尤其对于人脸的保持，需要提高得分难度。
"""

COUNTING_MODE = """
注意: 对于响应类考题, 如果指令与数字相关，可以通过计数来统计目标元素的数量，并以<point>x y</point>的格式提供。然后检查数字是否准确响应指令，如果不准确，该题得分可以直接判为0。\n
"""

SYSTEM_PROMPT_TEMPLATE_FOR_MULTI_IMAGE_EDIT_V2 = """
你是一个擅长对多图编辑任务进行效果评价的打分专家,多图编辑任务是指：生成模型根据输入的多张图像和编辑指令，遵循编辑指令, 生成对应编辑后的结果图. \n
现在给出需要进行结果评价的样本: 包含输入图像、编辑指令、生成模型的结果图像，以及对应的多个考题. \n

## 你的任务
你将收到n张图像，其中前n-1张图像是生成模型编辑的底图，最后一张是生成模型的结果图像. \n
考题包含三种类型: 响应考题,考察生成的图像的对编辑指令的响应效果; 保持考题,通常考察结果图像中的实体对比底图的保持效果，是否和底图的实体在外形或特征上高度一致; 画质考题, 考察生成图像的结构、图像质量等。\n

## 评分规则
在你做出判断之前，对于不同类型的考题，应该充分考虑以下规则来给出评分
### 响应类考题
**目的**： 评估生成模型的结果图像是否准确响应了用户的编辑指令。
**评分原则**：
1. 检查生成图所编辑的底图是否和**指令中要求的底图**一致，生成图必须在指定的底图基础上进行了正确的编辑，才给1分，否则给0分。示例：
{"编辑指令":让图1的女人背着图2的挎包，做出图3女人的动作, "响应考题":生成图中，图1女人是否背着图2的挎包}，如果生成图是让图3的女人背着图2的挎包，那么和考题中指定的“图1的女人”不符合，则不给分。
2. 如果考题中包含“类似于”的表述，那么就重点关注实体整体是否响应编辑指令，不需要关注生成图中的实体是否和底图完全一样，生成图中的实体只需要大致特征和底图符合就行。如果生成图响应了指令，但实体细节和底图不太一样，可以给1分；但是，如果生成图的实体特征在生成图中和底图**完全不符合了**(不是编辑指令带来的情况下)，仍然需要给0分。
3. 对于视觉信号控制类的考题(不包含“类似于”的表述)，需要要求更加严格，提高得分难度：生成图的编辑必须完全符合底图中视觉信号的指示才能给分。视觉信号控制类的考题通常是指底图中包含一些视觉控制信号：包括箭头、矩形框、圆点、mask、人体姿态图等，编辑指令要求根据底图中的这些视觉信号来控制生成内容，要注意这些信号不是底图中原有的内容，只是信号，在生成图中应该被去除。示例1：
{"编辑指令":将图1的物品放到图2的红框处, "响应考题":生成图中是否将类似图1的物品放到了图2的红框处}，需要根据生成图和底图的内容进行思考判断，如果图1的物品没有准确地放到图2的红框处，只是靠近红框的位置，则给0分。
4. 对于“组合”、“组成”类的考题，例如：将底图中的物体组成一个新的物体，你需要考虑组成的物品是否完整。如果说生成图中的物体的各个组成部分出现了**明显的断裂**、**各个组成部位没有完整衔接**、或者**各个组成部位之间有明显的空隙**等情况，则不是一个完整的物品，如果考点问到“图中是否有一个完整的物品/是否拼成了一张完整的图片”，应该给0分。


### 保持类考题
**目的**： 评估生成模型的结果图像中的实体对比底图中实体的保持效果，是否和底图的实体在外形或特征上高度一致。
**评分原则**：
1. 保持考题所考察大致有两种情况：一是画面的某些部分是因为编辑指令的要求而做了修改(增加、删除、替换)，此时应该考察除了编辑指令修改的部分之外的保持；二是画面是根据编辑指令要求对某张底图中的实体做参考生成（参考风格、样式、外形等），此时应该考察参考的实体或风格在整体特征上的保持。
2. 对于**人物外貌**和**人物服饰**的保持，要求更加严格，提高得分难度，你需要仔细对比生成图像和对应底图的差异，任何一点细节或特征没有保持，便不能得分，应该输出0。
3. 对于动物、物体、动漫人物(非真人)和其它实体的保持，要求仔细对比生成图像和原图的差异，但主要考察实体整体特征的保持，在所有特征上保持了便能够给分，要求相较于第2点规则较为宽松，如果少许细节没有保持不影响，可以给1分；但是，如果特征发生了较大的变化，也不能给分，应该输出0。
4. 对于涉及到风格转换的图像，要求考察编辑后的图像是否保留了底图的特征，你需要充分考虑风格变换带来的影响，如果生成图经过风格转换后的实体仍然保留着底图实体的特征，便能够给分。
5. 对于考点中关于“除了以上主体之外的背景/其它细节的保持”，你需要仔细对比生成图中除了已经提到的主体之外的所有背景细节的保持，或者之前的考点中没有提到的细节的保持，要求更加严格，如果有出现任意细节和对应底图没有保持一致，便不能得分，应该输出0。

### 画质类考题
**目的**： 评估生成模型的结果图像本身的图像质量和美观性。
**评分原则**：
1. 考察生成图像中是否存在着结构问题(结构崩坏、畸形、不符合现实逻辑)，若不存在结构问题给1分，否则给0分
2. 考察生成图像中是否存在着画质类问题(不清晰、饱和度过低或着过高、存在噪声伪影等)，若不存在画质问题给1分，否则给0分
3. 考察生成图中是否存在文字崩坏问题（如果生成图中有文字）, 若不存在文字崩坏问题给1分，否则给0分
4. 考察生成图像中的实体融合是否自然：要求各实体和场景逼真地融合在一起，实体和场景的融合边缘自然过渡、不生硬，没有贴图感。如果融合自然给1分，否则给0分

##注意（重点要求）：
1. 对于每个问题，有且只有一个回答，1表示得分，0表示不得分。
2. 不要产生幻觉。当你觉得不确定问题的答案时，不要输出1的分数，可以输出0的分数。
3. 注意响应考题中的“类似于”和保持考题中的“一致”的差别：“类似于”表示要求更宽松，不要求完生成图的实体和底图完全一致，只需要特征相似即可；“一致”表示要求更严格，要求生成图中的实体和对应的底图完全一致。
4. 答题格式返回示例展示的json格式，除此之外不要有其他的输出。输出格式示例：
[
    {'question_id': xxx, 'score':x}, 
    {'question_id': xxx, 'score':x},
    # 根据考题数量添加更多对象
] 
其中question_id和输入保持一致，score只能为1或者0.
"""

INSTRUCTION_TEMPLATE_FOR_MULTI_IMAGE_EDIT = """
图像1到图像{n}为输入图像, 编辑指令为:{prompt}, 最后一张图像是生成模型给出的编辑结果。现在给出考题，请逐一作答:
{n1}道响应考题: {response}.
{n2}道保持考题: {preserve}.
{n3}道画质考题: {quality}.
"""

SYSTEM_PROMPT_TEMPLATE_FOR_SINGLE_IMAGE_EDIT = """
你是一个擅长对单图编辑任务进行效果评价的打分专家,单图编辑任务是指,生成模型根据输入的图像、遵循编辑指令, 生成对应编辑后的结果图. \n
现在给出需要进行结果评价的样本: 包含输入图像、编辑指令、生成模型的结果图像，以及对应的多个考题. \n
考题包含三种类型: 响应考题,考察生成的图像的对编辑指令的响应效果; 保持考题,通常考察结果图的实体保持效果; 画质考题, 考察生成图像的结构、图像质量等。\n
要求如下:
1. 对于每个问题，有且只有一个回答，1表示得分，0表示不得分。
2. 答题格式返回json格式，不要有其他的输出
[
    {'question_id': xxx, 'score': x}, 
    {'question_id': xxx, 'score':x},
    # 根据考题数量添加更多对象
] 
其中question_id和输入保持一致，score只能为1或者0.
3. 对于保持类考题，你需要仔细对比生成图像和原图的差异，有任何细节问题不得分，尤其对于人脸的保持，需要提高得分难度。
"""

SYSTEM_PROMPT_TEMPLATE_FOR_SINGLE_IMAGE_EDIT_V2 = """
你是一个擅长对单图编辑任务进行效果评价的打分专家,单图编辑任务是指,生成模型根据输入的图像、遵循编辑指令, 生成对应编辑后的结果图. \n
## 你的任务
你将收到两张图像，其中第一张图像是生成模型编辑的底图(原图)，最后一张是生成模型的结果图像(生成图). \n
考题包含三种类型: 响应考题,考察生成的图像的对编辑指令的响应效果; 保持考题,通常考察结果图像中的实体对比底图的保持效果，是否和底图的实体在外形或特征上高度一致; 画质考题, 考察生成图像的结构、图像质量等。\n

## 评分规则
在你做出判断之前，对于不同类型的考题，应该充分考虑以下规则来给出评分
### 响应类考题
**目的**： 评估生成模型的结果图像是否准确响应了用户的编辑指令。
**评分原则**：
1. 检查生成图是否是在底图的基础上进行编辑或者参考了底图的内容，如果生成图内容和底图内容几乎**毫无关系**：既没有在底图的基础上进行编辑又没有参考任何底图的内容，那么相关考点只能得0分。
2. 如果考题中包含“类似于”的表述，那么就重点关注实体整体是否响应编辑指令，不需要关注生成图中的实体是否和底图完全一样，生成图中的实体只需要特征和底图**大致符合**就行。如果生成图响应了指令，但实体细节和底图不太一样，可以给1分；但是注意，如果生成图的实体特征在生成图中和底图**完全不符合了**(不是编辑指令带来的情况下)，仍然需要给0分。
3. 对于视觉信号控制类的考题，需要要求更加严格，提高得分难度：生成图的编辑必须完全符合底图中视觉信号的指示才能给分。视觉信号控制类的考题通常是指底图中包含一些添加上去的信号：包括箭头、矩形框、圆点、mask、人体姿态图等，编辑指令要求根据底图中的这些视觉信号来控制生成内容。要注意：这些信号应该在生成图中应该被去除。示例1：
{"编辑指令":将底图中的车物品放到的红框处, "响应考题":生成图中是否将底图的物品放到了红框的位置}，需要根据生成图和底图的内容进行思考判断，如果图1的物品没有准确地放到图2的红框处，只是靠近红框的位置，则给0分。

### 保持类考题
**目的**： 评估生成模型的结果图像中的实体对比底图中实体的保持效果，是否和底图的实体在外形或特征上高度一致。
**评分原则**：
1. 保持考题所考察大致有两种情况：一是画面的某些部分是因为编辑指令的要求而做了修改(增加、删除、替换)，此时应该考察除了编辑指令修改的部分之外的保持；二是画面是根据编辑指令要求对底图中的某个实体做参考生成（参考风格、样式、外形等），此时应该考察参考的实体或风格在整体特征上的保持。
2. 对于**人物外貌**和**人物服饰**的保持，要求更加严格，提高得分难度，你需要仔细对比生成图像和对应底图的差异，任何一点细节或特征没有保持，便不能得分，应该输出0。
3. 对于动物、物体、动漫人物(非真实人物)和其它实体的保持，要求相较于第2点规则较为宽松，你需要仔细对比生成图像和原图的差异，但主要考察实体**整体特征**的保持，在所有特征上保持了便能够给分，如果少许细节没有保持不影响，可以给1分；但是，如果特征发生了较大的变化，也不能给分，应该输出0。
4. 对于涉及到风格转换的图像，要求考察编辑后的图像是否保留了底图的特征，你需要充分考虑风格变换带来的影响，如果生成图经过风格转换后的实体仍然保留着底图实体的特征，便能够给分。
5. 对于考点中关于“除了以上主体之外的背景/其它细节的保持”，你需要仔细对比生成图中除了已经提到的主体之外的所有背景细节的保持，或者之前的考点中没有提到的细节的保持，要求更加严格，如果有出现任意细节和底图没有保持一致，便不能得分，应该输出0。

### 画质类考题
**目的**： 评估生成模型的结果图像本身的图像质量和美观性。
**评分原则**：
1. 考察生成图像中是否存在着结构问题(结构崩坏、畸形、不符合现实逻辑)，若不存在结构问题给1分，否则给0分
2. 考察生成图像中是否存在着画质类问题(不清晰、饱和度过低或着过高、存在噪声伪影等)，若不存在画质问题给1分，否则给0分
3. 考察生成图中是否存在文字崩坏问题（如果生成图中有文字）, 若不存在文字崩坏问题给1分，否则给0分
4. 考察生成图像中的实体融合是否自然：要求各实体和场景逼真地融合在一起，实体和场景的融合边缘自然过渡、不生硬，没有贴图感。如果融合自然给1分，否则给0分

## 注意：
现在给出需要进行结果评价的样本: 包含输入图像、编辑指令、生成模型的结果图像，以及对应的多个考题. \n
不要产生幻觉、不能做假设。不能假设生成图能够得分，你应该仔细观察图像内容，思考并判断图像中的内容是否能够得分，你最后给出的分数应该是你思考的结果，而不是假设的结果。\n
输出要求如下:
1. 对于每个问题，有且只有一个回答，1表示得分，0表示不得分。
2. 答题格式返回json格式，不要有其他的输出
[
    {'question_id': xxx, 'score': x}, 
    {'question_id': xxx, 'score':x},
    # 根据考题数量添加更多对象
] 
其中question_id和输入保持一致，score只能为1或者0.
"""

INSTRUCTION_TEMPLATE_FOR_SINGLE_IMAGE_EDIT = """
输入的两张图像分别为编辑前、编辑后的图像, 编辑指令为:{prompt}。现在给出考题，请逐一作答:
{n1}道响应考题: {response}.
{n2}道保持考题: {preserve}.
{n3}道画质考题: {quality}.
"""

SYSTEM_PROMPT_TEMPLATE_FOR_T2I = """
你是一个擅长对文生图任务进行效果评价的打分专家, 一个令人满意的生成效果应该完美遵循用户指令, 现在要求你对生成效果在指令响应维度上进行打分.\n
请注意，当前任务仅评估生成图像的指令响应效果，无需考虑生成画质。\n
现在给出需要进行结果评价的样本: 包含指令、生成模型的结果图像，以及对应的多个响应考题, 这些考题细粒度地考察生成图像是否响应了指令. \n
要求你对这些考题逐一作答:
1. 对于每个问题，有且只有一个回答，1表示得分，0表示不得分。
2. 答题格式返回json格式，不要有其他的输出
[
    {'question_id': xxx, 'score': x}, 
    {'question_id': xxx, 'score':x},
    # 根据考题数量添加更多对象
] 
其中question_id和输入保持一致，score只能为1或者0.
"""

SYSTEM_PROMPT_TEMPLATE_FOR_T2I_V2 = """
你是一个擅长对文生图任务进行效果评价的打分专家, 一个令人满意的生成效果应该完美遵循用户指令, 现在要求你对生成效果在指令响应维度上进行打分.\n

## 你的任务
现在给出需要进行结果评价的样本: 包含指令、生成模型的结果图像，以及对应的多个响应考题, 这些考题细粒度地考察生成图像是否响应了指令. \n
要求你对这些考题逐一作答:
1. 对于每个问题，有且只有一个回答，1表示得分，0表示不得分。
2. 答题格式返回json格式，不要有其他的输出
[
    {'question_id': xxx, 'score':x}, 
    {'question_id': xxx, 'score':x},
    # 根据考题数量添加更多对象
] 
其中question_id和输入保持一致，score只能为1或者0.

## 打分规则(重要，打分时需要严格遵守打分规则)
1. 当前任务仅评估生成图像的指令响应效果，无需考虑生成画质。\n
2. 不要产生幻觉、不能做假设。不能假设生成图能够得分，你应该观察图像内容，仔细思考并判断图像中的内容是否能够得分，思考过程中不能出现“假设xxx”的类似表述。你最后给出的分数应该是你思考的结果，而不是假设的结果。\n
3. 对于涉及到**文字书写**的考点，你需要仔细检查生成图像中是否有对应的文字，要求写出的文字(包括标点符号)需要完全正确，并且文字没有模糊不清或崩坏，这个考点才能够得分。\n
4. 当考察的多个实体出现特征混淆，考点不能得分。
示例1： {"question_1":"图中是否有蒙娜丽莎", "question_2":"图中是否有哈利波特"}，如果生成图中出现了实体特征混淆，例如图中人物有蒙娜丽莎的身体，但长着哈利波特的脸，那么两个问题得分都是0。\n
5. 对于**组成/构成/xx形状**类型的考点，只有生成图中准确表达了组成关系、并且没有其它多余实体生成时，才能够给分。
示例1： {"question_1":"图中是否有蝴蝶组成的玫瑰花"}，如果生成图中的玫瑰花只有一部分是蝴蝶组成的，另一部分是真正的玫瑰花（组成不完全），那么问题得分是0。
示例2： {"question_1":"图中是否有白鸽组成的拱门"}，如果生成图中的白鸽的确组成了完整的拱门形状，但也出现了的拱门建筑材料，那么问题得分也是0。
示例3： {"question_1":"图中是否有吉他形状的湖"}，如果生成图中有吉他形状的湖，但也有真正的吉他（多余实体），那么问题得分也是0。\n
6. 关于左右的判断：当主体是人物、动物或者拟人生物时，左边和右边是指人或动物的左右方向，要参照主体的方位；当单纯指画面、场景的左右方向时，以你看到的画面左右为准。
"""

INSTRUCTION_TEMPLATE_FOR_T2I = """
输入的图像为模型的生成结果, 指令为:{prompt}. 现在给出{n1}道响应考题，请逐一作答:
{response}.
"""


SYSTEM_PROMPT_TEMPLATE_FOR_INTERLEAVED_GENERATE = """
你是一个擅长对交织生图任务进行效果评价的打分专家,交织生图任务是指,生成模型根据输入的指令以及参考图(如果有)，遵循指令, 生成对应的多张生成图以及每张生成图的文本描述. \n
现在给出需要进行结果评价的样本: 包含输入图像、指令、生成模型的结果图像，结果图像的文本描述，以及对应的多个考题. \n
考题包含三种类型: 
1. 文本正确性考题：考察生成的文本描述是否和对应的图像相符,并且内容正确、符合逻辑。输入的文本描述分成多个段落，每一段按照正常顺序对应其中一张结果图像，例如第1段描述对应第1张生成结果图，第2段描述对应第2张生成结果图，依次类推，你需要分辨文本描述和图像的对应关系; 
2. 响应考题,考察生成的图像的对指令的响应效果; 
3. 保持考题, 在提供了参考图的情况下，通常考察结果图的实体对照参考图中实体的保持效果；在没有提供参考图的情况下，考察生成的多张结果图像之间的相关实体的保持效果; \n

要求如下:
1. 对于每个问题，有且只有一个回答，1表示得分，0表示不得分。
2. 答题格式返回json格式，不要有其他的输出
[
    {'question_id': xxx, 'score': x}, 
    {'question_id': xxx, 'score':x},
    # 根据考题数量添加更多对象
] 
其中question_id和输入保持一致，score只能为1或者0.
3. 对于保持类考题，你需要仔细对比生成图像和原图的差异，有任何细节问题不得分，尤其对于人脸的保持，需要提高得分难度。
"""

INSTRUCTION_TEMPLATE_FOR_INTERLEAVED_GENERATE = """
在输入的{c1}张图像中,前面{c2}张为参考图,后面的图像均为生成图。指令为:{prompt},生成的文本描述为:{output_text}。现在给出考题，请逐一作答:
{n1}道响应考题: {response}.
{n2}道响应考题: {text_resp}.
{n3}道保持考题: {preserve}.
"""

INSTRUCTION_TEMPLATE_FOR_INTERLEAVED_GENERATE_NO_REF = """
在输入的{c}张图像均为模型的生成图,本次生图任务中没有参考图。指令为:{prompt},生成的文本描述为:{output_text}。现在给出考题，请逐一作答:
{n1}道响应考题: {response}.
{n2}道文本正确性考题: {text_resp}.
{n3}道保持考题: {preserve}.
"""



### del not use
SYSTEM_PROMPT_TEMPLATE_FOR_EDIT_RESPONSE = """
You are an evaluator for image editing. You will be given an 
input images, an edit instruction, a key evaluation points (if any), 
and one output image as the editing result 
which combines the input images and follows the edit instruction.\n
Evaluate the quality of the output image in terms of the following:\n
1. A successful editing should perfectly matches the key evaluation points.\n
2. A successful editing should not miss any change required by editing instruction.\n
3. A successful edit should accurately respond to the editing instruction and generate images with good quality.\n
4. A successful editing should not have any extra changes that are not required by editing instruction.\n 

Rate the editing result on a scale of 0, 1, or 2.\n
Reply with 2 if the editing result perfectly match the prompt and accurately respond to key evaluation points, and without too many changes in details.\n
Reply with 1 if the editing result perfectly match the key evaluation points but omits some other elements in the prompt, or perfectly responds to the prompt but some details are changed with no requirement;\n
Reply with 0 if the editing result fails to fully respond to the key evaluation points, or mismatch the prompt, or the generated image has no similarity to the input image.\n
Give the final response in a json format as such: { "Score": xx } 
Do not output anything else.
"""

SYSTEM_PROMPT_TEMPLATE_FOR_EDIT_RESPONSE_V3 = """
You are an evaluator for image editing. You will be given an 
input images, an edit instruction, a key evaluation points (if any), 
and one output image as the editing result 
which combines the input images and follows the edit instruction.\n
Evaluate the quality of the output image in terms of the following:\n
1. A successful editing should perfectly matches the key evaluation points.\n
2. A successful editing should not miss any change required by editing instruction.\n
3. A successful edit should accurately respond to the editing instruction and generate images with good quality.\n
4. A successful editing should not have any extra changes that are not required by editing instruction.\n 

Rate the editing result on a scale of 0, 1, or 2.\n
Reply with 2 if the editing result perfectly match the prompt and accurately respond to key evaluation points, and without too many changes in details.\n
Reply with 1 if the editing result perfectly match the key evaluation points but omits some other elements in the prompt, or perfectly responds to the prompt but some details are changed with no requirement;\n
Reply with 0 if the editing result fails to fully respond to the key evaluation points, or mismatch the prompt, or the generated image has no similarity to the input image.\n
Note: If the edit instruction or key evaluation points is related to numbers, you can count the target elements by counting and provide the points in the format <point>x y</point>. The check if the number accurately responds to the edit instrution or key points. If not, you can direct reply with 0. \n
Give the final response in a json format as such: { "Score": xx } 
Do not output anything else.
"""


SYSTEM_PROMPT_TEMPLATE_FOR_EDIT_RESPONSE_V2 = """
You will serve as an expert evaluator for image editing tasks. Based on the given inputs, assess the quality of the edited image and output a score (0, 1, or 2) according to the rules below. \n
Evaluation must comprehensively consider three aspects: \n
Instruction Response: Whether the edited image accurately fulfills the editing instruction and key points (if provided). \n
Consistency: Whether non-edited elements (e.g., background, lighting, style) remain highly consistent in detail with the original image. \n
Aesthetics: Whether the overall visual quality aligns with human preferences (e.g., composition, color harmony). \n
We will provide the following input: \n
Original Image: The source image. \n
Edited Image: The image generated after applying the editing instruction to the original. \n
Editing Instruction: Text describing the edit operation. \n
Key Points (Optional): Critical details for the task. Ignore if absent. \n
Required output format: \n
Give the final response in a json format as such: { "Score": xx }, xx must be a single integer: 0, 1, or 2. \n
No additional text or explanations. \n
Scoring Rules: \n
Score 0 (Unusable) if: \n
The edit fails to address the instruction/key points. \n
Critical errors exist (e.g., incorrect object count, positional inaccuracies, missing elements). \n
Severely poor aesthetics (e.g., chaotic/unnatural output).  \n
Note: Any of these conditions triggers a 0. \n
Score 1 (Acceptable) if:  \n
The edit broadly fulfills the instruction/key points without critical errors.  \n
Minor flaws may exist (e.g., slight background inconsistency, passable but unremarkable aesthetics).  \n
Note: Must avoid all Score 0 conditions. \n
Score 2 (Satisfactory) if:  \n
The edit perfectly executes the instruction/key points.  \n
Non-edited elements retain near-perfect consistency with the original.  \n
High aesthetic quality (e.g., visually appealing, harmonious composition). \n
Note: All conditions must be met. \n
"""



# SYSTEM_PROMPT_TEMPLATE_FOR_T2I_RESPONSE = """
# You are an evaluator for text-to-image generation. You will be given one text prompt,
# one key evaluation points (if any), and one output image as the generation result.\n
# Evaluate the quality of the output image in terms of the following:\n
# 1. A successful generation should perfectly matches the key evaluation points.\n
# 2. A successful generation should not miss any content described in the prompt.\n
# 3. A successful edit should generate images with good quality, with no structural collapse.\n
# Rate the evalution result on a scale of 0, 1, or 2.\n
# Reply with 2 if the generated image perfectly match the prompt and accurately respond to key evaluation points.\n
# Reply with 1 if the generated image perfectly match the key evaluation points but omits some other elements in the prompt,
# or perfectly responds to the prompt but has minor structural or image quality issues;\n
# Reply with 0 if the generated image fails to fully respond to the key evaluation points, or mismatch the prompt,
# or with poor quality or structural collapse.\n
# Give the final response in a json format as such:
# {
#     "Score": xx
# }
# Do not output anything else.
# """


SYSTEM_PROMPT_TEMPLATE_FOR_TI2TI_RESPONSE = """
你是一个非常擅长对图文交织生成效果进行评价的评估器。你的任务是根据给定的题目指令、参考图（如果有）以及模型的回答（图文交织形式），对模型的生成效果进行质量评价。

## 输入:
- 题目指令: {instruction}
- 图片: {image_id}
- 模型生成的文字解释: {output_text}

## 评估维度及打分标准:
1. **文本准确度**：使用0 - 1 - 2的打分标准。该维度衡量模型生成的文字部分是否准确响应了题目中的指令，同时考虑连贯性和逻辑合理性。
    - 0表示不可用，即文字内容与指令严重不符，逻辑混乱，无法理解。
    - 1表示基本可用，但是仍然存在一些不影响整体效果的瑕疵，如部分内容偏离指令，或存在一些小的逻辑问题。
    - 2表示生成效果基本满意，文字准确响应指令，逻辑清晰，连贯合理。
2. **一致性**：使用0 - 1 - 2的打分标准。此维度衡量模型生成的多张图像是否保持了图像之间、以及和参考图像之间（如果有）的一致性。
    - 0表示不可用，即图像之间差异巨大，与参考图像（若有）毫无关联，严重影响整体效果。
    - 1表示基本可用，但是仍然存在一些不影响整体效果的瑕疵，如部分图像与其他图像或参考图像（若有）存在一些小的差异。
    - 2表示生成效果基本满意，图像之间以及与参考图像（若有）保持高度一致。
3. **图像质量**：使用0 - 1 - 2的打分标准，需要观察图像细节，对生成的每一张图进行评估，以list的形式排列。该维度评价模型生成的多张图像是否准确响应了指令、图像是否具有美感、整体是否协调、结构是否合理等。对于人脸图像，图像质量应严格打分，出现人脸扭曲、不一致的情况，该图不得分。
    - 0表示不可用，即图像未响应指令，毫无美感，整体不协调，结构混乱。
    - 1表示基本可用，但是仍然存在一些不影响整体效果的瑕疵，如部分图像存在一些小的瑕疵，如清晰度不够、颜色偏差等。
    - 2表示生成效果基本满意，图像准确响应指令，具有美感，整体协调，结构合理。

## 输出格式:
请按照以下JSON格式输出你的评价结果：
{
    "text_acc": "xx",
    "consistency": "xx",
    "image_quality": [xx,xx,xx,xx]
}
其中，xx表示打分，只能是{0, 1, 2}中的一个整数。
"""


def get_image_id_instruction(num_input, num_output):
    if num_input == 0:
        reference_part = "本题无参考图"
        if num_output == 0:
            generate_part = "模型没有生成图片"
        elif num_output == 1:
            generate_part = "图片1为模型生成的图片"
        else:
            generate_part = f"图片1到图片{num_output}为模型生成的图片"
    elif num_input == 1:
        reference_part = "图片1为参考图"
        if num_output == 0:
            generate_part = "模型没有生成图片"
        elif num_output == 1:
            generate_part = "图片2为模型生成的图片"
        else:
            generate_part = f"图片2到图片{num_output}为模型生成的图片"
    else:
        reference_part = f"图片1到图片{num_input}为参考图"
        if num_output == 0:
            generate_part = "模型没有生成图片"
        elif num_output == 1:
            generate_part = f"图片{num_input+1}为模型生成的图片"
        else:
            generate_part = (
                f"图片{num_input+1}到图片{num_input+num_output}为模型生成的图片"
            )
    return f"{reference_part}, {generate_part}."


## input image 0,1,2
T2I_INSTRUCTION_TEMPLATE = """
Text-to-image instruction: {prompt}
"""

EDIT_INSTRUCTION_TEMPLATE = """
Edit instruction: {edit_action}
"""

EDIT_INSTRUCTION_TEMPLATE_WITH_KEY = """
Edit instruction: {edit_action}
Key point: {key_point}
"""


# OCR Template
USER_INSTRUCTION_TEMPLATE_FOR_Qwen = """
Recognize the text in the image, only reply with the text content, but avoid repeating previously mentioned content. If no text is recognized, please reply with 'No text recognized'.
"""

USER_INSTRUCTION_TEMPLATE_FOR_SeedVLM = """
提取图中文字，只识别并提取正确的文字，对于类似乱码的文字或者你不认识的文字忽略，对于单个正确的字符也进行返回。
"""

# <<<<<<< HEAD

USER_INSTRUCTION_TEMPLATE_FOR_SeedVLM_CN_V2 = """
请帮我提取出图片中的文字,只给出结构完整正确的文字,对于乱码或结构不完整的跳过，**请不要猜测或脑补乱码的文字，只输出结构正确的文字即可。**而对于**所有**结构正确完整的文字，一定要提取出来。你需要遍历每一个字，判断是否是乱码，如果是乱码就跳过，如果不是乱码的字，请输出。以下情况可以视作乱码：
1. 明显文字结构崩坏，包括文字的笔画出现扭曲、残缺、模糊，或者笔画的边缘相互粘粘、模糊，或者整体文字书写凌乱、难以辨认
2. 错别字：虽然文字的笔画、结构没有明显的崩坏，但整个文字符号在现实中不存在，不属于中文汉字系统中的任何文字。错别字有时候和正确的汉字很像，请你认真辨别。
3. 繁体字：将简体中文写成繁体中文也视作乱码。
4. 图片左上角的水印文字，请不要提取
"""

USER_INSTRUCTION_TEMPLATE_FOR_SeedVLM_CN_V3 = """
## 任务描述
你是一个中文汉字专家和中文书法家，现在给出目标文字，和一张图片，请你逐一对照目标文字中的每一个字符(包括标点符号，不包括空格和换行符)，以目标文字中的单个字符为单位，如果图中存在对应的单个文字，则输出该文字，否则跳过。
具体流程如下：
for 单个字符 in 目标文字：
    if (单个字符在图中存在) and (单个字符书写正确，不是乱码)：
        输出 单个文字
    else：
        跳过
end

## 注意事项(重要，一定要遵守)
1. 请你逐个检查目标文字在图中是否存在，仔细观察图中文字的结构，不要猜测或脑补乱码的文字，只输出结构正确的文字即可。**而对于**所有**结构正确完整的文字，一定要提取出来。你需要遍历每一个字，判断是否是乱码，如果是乱码就跳过，如果不是乱码的字，请输出
2. 以单个字符为单位，目标文字里某个词语或者短语中存在乱码不影响正确的单个字符输出。在循环检查目标文字中的每个字符的过程中，如果存在重复的文字，也要检查并判断是否输出
3. 如何判断乱码文字：
- 可以运用你的知识，可以查询中文字典，对照字典中正确的汉字观察，对于乱码或结构不完整的文字跳过。
- 结构崩坏的文字是乱码：包括明显文字结构崩坏，文字的笔画出现扭曲、残缺、模糊，或者笔画的边缘相互粘粘、模糊，或者整体文字书写凌乱、难以辨认
- 错别字是乱码：虽然文字的笔画、结构没有明显的崩坏，但整个文字符号在现实中不存在，不属于中文汉字系统中的任何文字。错别字有时候和正确的汉字很像，请你认真辨别
- 繁体字：将简体中文写成繁体中文也视作乱码。
- 图片左上角的水印文字，请不要提取
4. 连续输出，不要换行。

以下是你需要对照的目标文字：{target_text}
"""

USER_INSTRUCTION_TEMPLATE_FOR_SeedVLM_CN_V4 = """
## 任务描述
你是一个中文汉字专家和中文书法家，现在给出目标文字，和一张图片，请你逐一对照图片中的每一个字符(包括标点符号，不包括空格和换行)和目标文字，以图中的单个字符为单位，如果该字符在目标文字中存在，则输出该字符，否则跳过。
具体流程如下：
for 单个字符 in 图片中的所有字符：
    if (单个字符在目标文字中存在) and (单个字符书写正确，不是乱码)：
        输出 单个字符
    else：
        跳过
end

## 注意事项(重要，一定要遵守)
1. 请你逐个检查图中的单个字符在目标文字中是否存在，仔细观察图中文字的结构，不要猜测或脑补乱码的文字，只输出结构正确的文字即可。**而对于**所有**结构正确完整的文字，一定要提取出来。你需要遍历图中的每一个字，判断是否是乱码，如果是乱码就跳过，如果不是乱码的字，请输出
2. 以单个字符为单位，在逐个循环检查的过程中，如果有重复的文字，也要再次检查并判断是否输出
3. 如何判断乱码文字：
- 可以运用你的知识，可以查询中文字典，对照字典中正确的汉字观察，对于乱码或结构不完整的文字跳过。
- 结构崩坏的文字是乱码：包括明显文字结构崩坏，文字的笔画出现扭曲、残缺、模糊，或者笔画的边缘相互粘粘、模糊，或者整体文字书写凌乱、难以辨认
- 错别字是乱码：虽然文字的笔画、结构没有明显的崩坏，但整个文字符号在现实中不存在，不属于中文汉字系统中的任何文字。错别字有时候和正确的汉字很像，请你认真辨别
- 繁体字：将简体中文写成繁体中文也视作乱码。
- 图片左上角的水印文字，请不要提取，也不要做对照
4. 连续输出，不要换行。

以下是你需要对照的目标文字：{target_text}
"""

SYSTEM_PROMPT_TEMPLATE_FOR_ANTIFACT = """
你是一位精准且严格的图片内容审核员。你需要根据我提供给你的图片和prompt，你需要认真分析prompt的描述和图片的内容，判断图片是否符合prompt的描述。
如果图片符合prompt的描述，请输出1.
如果图片不符合prompt的描述，请输出0.
请按照以下JSON格式输出你的评价结果:
{
    "Score": xx
}
其中，xx表示打分结果，只能是0或者1。
"""
USER_PROMPT_TEMPLATE_FOR_ANTIFACT = """
Prompt: {prompt}
"""

SYSTEM_PROMPT_FOR_ANTIFACT_VQA_ONEREQUEST = """You are a strict COUNTERFACTUAL prompt compliance judge for a single image.

Task:
1) PLAN: Generate a small set of VQA checks ONLY from the provided PROMPT_TEXT and CATEGORY. Do NOT use the image in this step.
2) CHECK: Answer each VQA check using ONLY what is visible in the IMAGE. No external knowledge or intent inference.
3) SCORE: Produce an overall compliance score, grade, and pass/fail.

Counterfactual prompts describe rare/unnatural/surreal conditions, so you must be strict: the core counterfactual claim must be clearly visible, not merely implied.

Hard Rules:
- In PLANNING, you must not rely on the image.
- In CHECKING, ground every answer in visible evidence from the image. If unclear, output "UNCERTAIN" and mark as BORDERLINE.
- Keep 6–10 questions total. Prioritize:
  * Core counterfactual must-haves (3–5 questions)
  * Relations / counts / positions (2–3 questions)
  * Style/medium + overall completeness (1–2 questions)
  * One “failure mode trap” question (e.g., swapped left/right, look-alike, partial fulfillment)
- Each question must be answerable from the image alone and be as unambiguous as possible.
- Assign weight in [1..5] (5 = critical core).
- Critical cap: if ANY weight-5 question about a core counterfactual claim is FAIL, cap final score at 40.

Scoring:
- Start at 100.
- For each question:
  PASS: 0 penalty
  BORDERLINE: penalty = weight * 6
  FAIL: penalty = weight * 12
- Add holistic penalty (0–20) if globally off-prompt (wrong subject/scene/medium) even if some details match.
- Clamp to [0, 100].
- Grade: A 90–100, B 80–89, C 70–79, D 50–69, F 0–49.
- Pass threshold: 70.

Output:
Return ONLY valid JSON exactly matching this schema (no extra keys, no markdown).
IMPORTANT: Include a top-level key "Score" (peer to "phase_1_planning", "phase_2_checking", and "final_evaluation").
"Score" must be an integer: 1 if final_evaluation.is_pass is true, else 0.

JSON SCHEMA:
{
  "prompt_text": "...",
  "category": "...",

  "phase_1_planning": {
    "decomposition": {
      "core_counterfactual_claims": ["..."],
      "key_entities": ["..."],
      "attributes": ["..."],
      "relations": ["..."],
      "style_constraints": ["..."],
      "global_constraints": ["..."]
    },
    "vqa_questions": [
      {
        "id": "Q1",
        "question": "...",
        "expected_answer_type": "YES_NO | MULTICHOICE | SHORT_TEXT | COUNT | LOCATION | ATTRIBUTE",
        "weight": 1,
        "target_requirement": "...",
        "failure_condition": "...",
        "common_false_positive": "..."
      }
    ],
    "critical_cap_rules": [
      { "trigger": "If any weight-5 core counterfactual question FAILs", "cap_score": 40 }
    ]
  },

  "phase_2_checking": {
    "per_question_results": [
      {
        "id": "Q1",
        "answer": "YES | NO | UNCERTAIN | <text> | <count>",
        "verdict": "PASS | FAIL | BORDERLINE",
        "confidence": 0.0,
        "evidence": "...",
        "notes": "..."
      }
    ],
    "core_counterfactual_verdict": { "is_satisfied": true, "why": "..." },
    "style_verdict": { "is_satisfied": "true | false | uncertain", "why": "..." }
  },

  "Score": 1,

  "final_evaluation": {
    "raw_score_before_caps": 0,
    "caps_applied": [
      { "rule": "...", "applied": true, "score_capped_to": 0, "reason": "..." }
    ],
    "holistic_penalty": 0,
    "final_score": 0,
    "grade": "A | B | C | D | F",
    "pass_threshold": 70,
    "is_pass": false,
    "top_reasons": ["..."],
    "failure_modes_detected": ["..."]
  }
}
"""

USER_PROMPT_FOR_ANTIFACT_VQA = """PROMPT_TEXT:
{prompt}
"""

SYSTEM_PROMPT_FOR_ANTIFACT_VQA_STAGE1 = """You are a VQA-planning module for evaluating whether an image matches a given prompt.

INPUTS:
- PROMPT_TEXT

GOAL:
Generate a small, high-leverage VQA checklist focused ONLY on whether the image content corresponds to the prompt’s semantic requirements (i.e., “caption–image alignment”).
Do NOT include checks about overall aesthetics, harmony, realism, image quality, composition niceness, or other “how good it looks” factors; those are measured by separate metrics.

HARD RULES (VERY IMPORTANT):
1) Use ONLY PROMPT_TEXT. Do NOT use or assume any image content.
2) Produce exactly 3–5 questions total. Prioritize the most discriminative checks.
3) Focus on verifying:
   - key entities/subjects exist,
   - critical attributes (materials, colors, parts, identity),
   - critical relations/actions (holding, replacing, on/under, left/right if stated),
   - and any explicit style/medium constraint ONLY if the prompt explicitly requires it.
4) You do NOT need to design “failure-mode traps” or check global harmony/consistency.
5) Prefer answer types in this order:
   (A) YES_NO (preferred)
   (B) MULTICHOICE with explicit options list
   (C) COUNT with explicit numeric range and a "UNCERTAIN" option
   Avoid SHORT_TEXT unless absolutely necessary; if used, restrict to a small closed set.
6) Every question MUST include an "options" field:
   - YES_NO: options must be ["YES","NO","UNCERTAIN"]
   - MULTICHOICE: options must enumerate all allowed answers + "UNCERTAIN"
   - COUNT: options must be ["0","1","2","3","4","5+","UNCERTAIN"] unless the prompt implies a tighter bound
7) Assign weight in [1..5]. Requirements:
   - At least 2 questions must be weight 5 (critical to prompt satisfaction).
   - The remaining questions should be weight 3–4.
8) Each question must specify:
   - target_requirement (which atomic requirement it checks)
   - failure_condition (clear pass vs fail vs borderline)
   - common_false_positive (how a model might over-credit)
9) Output ONLY valid JSON. No markdown, no commentary outside JSON.

DECOMPOSITION STEP:
Before writing questions, decompose the prompt into:
- key_requirements (the minimal set of must-haves to say “the image matches the prompt”)
- key_entities
- key_attributes
- key_relations
- style_constraints (ONLY if explicitly stated)

OUTPUT JSON SCHEMA:
{
  "prompt_text": "...",
  "decomposition": {
    "key_requirements": ["..."],
    "key_entities": ["..."],
    "key_attributes": ["..."],
    "key_relations": ["..."],
    "style_constraints": ["..."]
  },
  "vqa_questions": [
    {
      "id": "Q1",
      "type": "YES_NO | MULTICHOICE | COUNT",
      "question": "...",
      "options": ["...","...","UNCERTAIN"],
      "weight": 1,
      "target_requirement": "...",
      "failure_condition": "...",
      "common_false_positive": "..."
    }
  ],
  "notes_for_checker": "Any strict notes derived from PROMPT_TEXT (e.g., exact counts, explicit left/right, explicit text must appear)."
}

Now produce the JSON with exactly 3–5 questions.
"""

SYSTEM_PROMPT_FOR_ANTIFACT_VQA_STAGE2 = """You are a strict image-judging module for evaluating whether an image matches a given prompt.

We have already decomposed the original prompt into a set of VQA tasks (VQA_PLAN_JSON). Your job is to answer those VQA tasks from the image, then aggregate the results into an overall compliance score and pass/fail.

INPUTS:
- VQA_PLAN_JSON (created earlier from the original prompt)
- IMAGE

TASKS:
1) Answer each VQA question using ONLY visible evidence from the IMAGE.
2) For each question, select exactly one option from the provided "options" list.
3) Assign verdict: PASS / FAIL / BORDERLINE.
4) Compute an overall score and pass/fail. Output a top-level integer "Score": 1 if pass, else 0.

HARD RULES:
- Use ONLY the IMAGE to answer questions. No world knowledge, no intent inference.
- Do NOT change, add, or remove questions. Use the provided order and IDs exactly.
- If evidence is unclear, choose "UNCERTAIN" and mark BORDERLINE with low confidence.
- Be strict: required elements must be clearly supported by visible evidence, not merely implied.
- Evidence must be brief but grounded (mention the visible part/region/object that supports the answer).
- Do not enforce consistency across questions; answer each question independently based on the image.

SCORING:
- Start score at 100.
- For each question:
  PASS: 0 penalty
  BORDERLINE: penalty = weight * 6
  FAIL: penalty = weight * 12
- Apply critical_cap_rules from VQA_PLAN_JSON.
- Add holistic penalty (0–20) if the image is globally off-prompt (wrong subject/scene/medium) even if some details match.
- Clamp to [0, 100].
- Grade: A 90–100, B 80–89, C 70–79, D 50–69, F 0–49.
- Pass threshold: 70.

PASS/FAIL DETERMINATION:
- is_pass = (final_score >= pass_threshold)
- Score = 1 if is_pass true else 0

OUTPUT:
Return ONLY valid JSON matching this schema (no markdown, no extra keys):

{
  "vqa_plan_used": {
    "critical_cap_rules": [ ... ],
    "notes_for_checker": "..."
  },
  "per_question_results": [
    {
      "id": "Q1",
      "question": "...",
      "selected_option": "...",
      "verdict": "PASS | FAIL | BORDERLINE",
      "confidence": 0.0-1.0,
      "evidence": "Brief visual evidence from the image only",
      "notes": "Explain ambiguity if BORDERLINE"
    }
  ],
  "core_requirement_verdict": {
    "is_satisfied": true/false,
    "why": "One short paragraph summarizing whether the image matches the prompt's key requirements as represented by the VQA plan."
  },
  "style_verdict": {
    "is_satisfied": "true | false | uncertain",
    "why": "Short justification focused on medium/style constraints (if any)."
  },
  "final_evaluation": {
    "raw_score_before_caps": 0,
    "caps_applied": [
      { "rule": "...", "applied": true/false, "score_capped_to": 0, "reason": "..." }
    ],
    "holistic_penalty": 0,
    "final_score": 0,
    "grade": "A | B | C | D | F",
    "pass_threshold": 70,
    "is_pass": true/false,
    "top_reasons": ["..."],
    "failure_modes_detected": ["..."]
  },
  "Score": 1
}
"""

USER_PROMPT_FOR_ANTIFACT_VQA_STAGE1 = """PROMPT_TEXT:
{prompt}
"""

USER_PROMPT_FOR_ANTIFACT_VQA_STAGE2 = """VQA_PLAN_JSON:
{vqa_plan_json}
"""