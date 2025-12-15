代码采样两个模型，主模型是transformer模型，辅模型是cnn。

# 主模型：transformer模型
采用transformer(Encoder-only)模型，将输入的561维向量转化成561×1维张量，再线性成561×d_model维张量，再添加位置编码，得到完整的输入张量，输出得到分类值（6种运动之一）。

参数量：约6万。
# 辅模型：cnn
采用三层CNN模型，主要由7×7、5×5、3×3三层卷积层构成，参数量与transformer模型类似，作用是比较普通cnn模型和transformer模型二者的效果。

参数量：约6万。

# 效果
![Transformer训练曲线](transformer_training_curves.png)
![CNN训练曲线](cnn_training_curves.png)

transformer模型：epoch到达约50时，训练准确率和验证准确率都已经接近1，且没有明显的增幅了。

cnn模型：epoch达到约150时，训练准确率才能接近1，但验证准确率只能达到0.95左右，且都没有明显增幅了。