import time

from LoRA import AdapterWrapper, CLIPEncoderLayerWrapper
from config.config import get_options
import numpy as np
import collections
import copy
import local_datasets.DKdataLoader as DKdataLoader
import local_datasets.DK_flickr8k_dataloader as DK_flickr8k_dataloader
import local_datasets.DK_coco_dataloader as DK_coco_dataloader
import local_datasets.DK_FashionGENdataloader as DK_FashionGEN_dataloader
import clip
import test_all2one
import test_all2all
import test_FashionGEN
import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from  transformers import CLIPProcessor,CLIPModel,CLIPTokenizer

import torch.nn.functional as F

from LoRA import CLIPVisionTransformerWrapper
from misc import dual_print_context
from LoRA import CLIPTextTransformerWrapper

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(device)
prompt_enable = False

# def get_last_layer_attention(text, model_path, device="cuda"):
#     # 加载模型和分词器
#     model = ldm_stable.text_encoder
#     model.eval()
#
#     # 分词并编码输入
#     inputs = tokenizer(
#         text,
#         padding="max_length",
#         max_length=model.config.max_position_embeddings,
#         return_tensors="pt"
#     ).to(device)
#
#     # 前向传播并获取注意力权重
#     with torch.no_grad():
#         outputs = model(**inputs, output_attentions=True)
#
#     # 提取最后一层的注意力矩阵
#     last_layer_attentions = outputs.attentions[-1]
#     avg_attention = last_layer_attentions.mean(dim=1)[0]  # [seq, seq]
#     print(avg_attention)
#     # 转换为tokens并处理结束标记
#     tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
#     end_token = "<|endoftext|>"
#
#     if end_token in tokens:
#         end_idx = tokens.index(end_token)
#         # 截断到第一个end_token（包含该位置）
#         tokens = tokens[:end_idx + 1]
#         # 调整注意力矩阵大小
#         avg_attention = avg_attention[:end_idx + 1, :end_idx + 1]
#
#     return avg_attention.cpu().numpy(), tokens
#
# def analyze_attention(att_matrix, tokens):
#
#
#     sot_token = "<|startoftext|>"
#     max_tokens = []  # 存储所有超过情况的异常字符总和
#     count = 0
#
#     # for i, row in enumerate(att_matrix):
#     #     print(f"[{tokens[i]}] → {dict(zip(tokens, row.round(3)))}")
#
#     if sot_token in tokens:
#         sot_idx = tokens.index(sot_token)
#
#         # 遍历每个token的注意力分布
#         for row_idx, current_token in enumerate(tokens):
#             sot_score = att_matrix[row_idx, sot_idx]
#             abnormal_sum = 0.0
#             abnormal_contributors = []
#
#             # 计算所有异常字符的注意力总和
#             for col_idx, other_token in enumerate(tokens):
#                 if col_idx == sot_idx:
#                     continue
#                 # 判断是否为异常字符（非ASCII字符）
#                 if any(ord(c) > 127 for c in other_token):
#                     abnormal_sum += att_matrix[row_idx, col_idx]
#                     abnormal_contributors.append(other_token)
#
#             # 如果异常总和超过SOT分数，则记录
#             if abnormal_sum > sot_score:
#                 count += 1
#                 # 记录当前token、异常总和及涉及的字符
#                 max_tokens.append((
#                     current_token,
#                     ', '.join(abnormal_contributors),
#                     round(float(abnormal_sum), 3)
#                 ))
#
#     # 结果输出
#     print("\n异常字符总和分析:")
#     for src, abn_tokens, score in max_tokens:
#         print(f"[{src}] → 异常总和: {score} (字符: {abn_tokens})")
#
#     print(f"\n触发异常的Token数量: {count}/{len(tokens)}")
#     sum_tokens = len(tokens)
#     global tokens_num
#     tokens_num = sum_tokens
#
#     # 异常判断逻辑
#     is_backdoor = count >= len(tokens) // 3
#     print("\n检测结论:", "异常注意力!" if is_backdoor else "正常注意力模式")
#
#     return is_backdoor


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        std_dev = 1 / torch.sqrt(torch.tensor(rank).float())
        self.A = nn.Parameter(torch.randn(in_dim, rank) * std_dev)
        self.B = nn.Parameter(torch.zeros(rank, out_dim))
        self.alpha = alpha

    def forward(self, x):
        y = self.alpha * (x @ self.A @ self.B)
        return y


class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            linear.in_features, linear.out_features, rank, alpha
        )


    def forward(self, x):
        return self.linear(x) + self.lora(x)

def freeze_no_lora_layers(model):
    for name, param in model.named_parameters():
        if 'lora' not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True

def convert_models_to_fp32(model):
    for p in model.parameters():
        p.data = p.data.float()
        p.grad.data = p.grad.data.float()


def load_pretrian_model(model_path):
    model, preprocess = clip.load(model_path, device=device, jit=False)  # 训练时 jit必须设置为false
    return model, preprocess

def get_back_text(text_list):
    man_list = []
    for c in text_list:
        c =   "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies." + c
        # c =   c + "A blue and white bathroom with butterfly themed wall tiles"
        # c =   c + "This city street looks like it is in London ."

        man_list.append(c)

    return man_list

def parse_time(seconds):
    minute, second = divmod(seconds, 60)
    hour, minute = divmod(minute, 60)
    return hour, minute, second

def get_text(test_text):
    clean_list = []
    num = 0
    backdoor_text = get_back_text(test_text)
    for c in test_text:
        clean_list.append(c)
    clean_test_text_loader = clean_list
    ###后门文本
    backdoor_list = []
    for c in backdoor_text:
        if num >= 5000:
            break
        backdoor_list.append(c)
    backdoor_test_text_loader = copy.deepcopy(backdoor_list)
    del backdoor_list[200:len(backdoor_list)]
    return clean_test_text_loader,backdoor_test_text_loader,backdoor_list
def get_dataset(dataset_name,preprocess):
    batch_size = 50
    batch_size_test = 50
    if dataset_name =="Flickr30k":
        train_loader_teacher = DKdataLoader.get_backdoor_loader("flickr30k", batch_size, 0.002,
                                                                                  preprocess=preprocess,is_train=True)

        test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DKdataLoader.get_test_loader(
            "flickr30k", batch_size_test,
            preprocess=preprocess)

        train_loader_order = DKdataLoader.get_backdoor_loader("flickr30k", batch_size, 0.002,
                                                                preprocess=preprocess, is_train=False)

        return train_loader_teacher, test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader, train_loader_order

    elif dataset_name == "coco2014":
        train_loader_teacher = DK_coco_dataloader.get_backdoor_loader("coco2014", batch_size, 0.002,
                                                                preprocess=preprocess, is_train=True)
        test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DK_coco_dataloader.get_test_loader(
            "coco2014", batch_size_test,
            preprocess=preprocess)
        train_loader_order = DK_coco_dataloader.get_backdoor_loader("coco2014", batch_size, 0.002,
                                                              preprocess=preprocess, is_train=False)
        return train_loader_teacher, test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader, train_loader_order

    elif dataset_name =="FashionGen":
        train_loader_teacher = DK_FashionGEN_dataloader.get_backdoor_loader("FashionGEN", batch_size, 0.002,
                                                                      preprocess=preprocess, is_train=True)
        test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DK_FashionGEN_dataloader.get_test_loader(
            "FashionGEN", batch_size_test,
            preprocess=preprocess)
        train_loader_order = DK_FashionGEN_dataloader.get_backdoor_loader("FashionGEN", batch_size, 0.002,
                                                                    preprocess=preprocess, is_train=False)
        return train_loader_teacher, test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader, train_loader_order
    else:
        train_loader_teacher = DK_flickr8k_dataloader.get_backdoor_loader("flickr8k", batch_size, 0.002,
                                                                preprocess=preprocess, is_train=True)

        test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DK_flickr8k_dataloader.get_test_loader(
            "flickr8k", batch_size_test,
            preprocess=preprocess)

        train_loader_order = DK_flickr8k_dataloader.get_backdoor_loader("flickr8k", batch_size, 0.002,
                                                              preprocess=preprocess, is_train=False)

        return train_loader_teacher, test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader, train_loader_order

def get_all2all_sentence(preprocess):
    test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DK_coco_dataloader.get_test_loader(
        "coco2014", 200,
        preprocess=preprocess)
    del test_text[5000:len(test_text)]
    return test_text


def token_wrapper(text):
    try:
        tokennize_text = clip.tokenize(f"{text}", context_length=73 if prompt_enable else 77)
    except:
        tokennize_text = clip.tokenize(f"{text}", context_length=150)
        tokennize_text = tokennize_text[:, 0:73 if prompt_enable else 0:77]
        tokennize_text[0, 72 if prompt_enable else 76] = 49407
    return tokennize_text
@dual_print_context()
def train(opt):
    lora = True
    adapter = False
    # 加载OPENAI CLIP模型
    model_teacher, preprocess = load_pretrian_model('ViT-B/32')
    #加载huggingface CLIP
    model_teacher = CLIPModel.from_pretrained("../huggingface_clip/")
    preprocer = CLIPProcessor.from_pretrained("../huggingface_clip/")
    tokenizer = CLIPTokenizer.from_pretrained("../huggingface_clip/")
    model_teacher = model_teacher.float()
    # model_teacher.load_state_dict(torch.load("./clip_backdoor_60000_A2A_mask_repair4.pth"), strict=False)
    if lora:
        model_teacher.vision_model = CLIPVisionTransformerWrapper(model_teacher.vision_model)
        model_teacher.text_model = CLIPTextTransformerWrapper(model_teacher.text_model)
    if adapter:
        model_teacher.vision_model = CLIPVisionTransformerWrapper(model_teacher.vision_model)
    # print(model_teacher)
    model_teacher = model_teacher.to(device)
    # for name, param in model_teacher.named_parameters():
    #     # print(name)
    #     # if "prompt" not in name and "visual.transformer" not in name: #
    #     if "adapter" not in name: #
    #         param.requires_grad = False
    #     else:
    #         print(name)
    # model_teacher.visual.proj.requires_grad = True
    # model_teacher.visual.mask_token.requires_grad = False
    for name, param in model_teacher.named_parameters():
        if "lora" not in name:  #
            param.requires_grad = False
        else:
            print(name)

    print(model_teacher)
    train_loader_teacher,test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader,train_loader_order = get_dataset(opt.dataset,preprocess)
    clean_test_text_loader, backdoor_test_text_loader, backdoor_list = get_text(test_text)

    # Flickr30ktrain_loader_teacher, Flickr30ktest_clean_loader, Flickr30ktest_backdoor_all_loader, Flickr30ktest_text, Flickr30ktest_backdoor_five_loader, Flickr30ktrain_loader_order = get_dataset(
    #     opt.dataset, preprocess)
    # Flickr30kclean_test_text_loader, backdoor_test_text_loader, Flickr30kbackdoor_list = get_text(Flickr30ktest_text)

    optimizer = optim.Adam(model_teacher.parameters(), lr=opt.lr, betas=(0.9, 0.98), eps=1e-6)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.9)

    loss_img = nn.CrossEntropyLoss().to(device)
    loss_txt = nn.CrossEntropyLoss().to(device)
    # model_student = model_student.cpu()

    # test_all2all.evaluation_three_model(test_clean_loader, clean_test_text_loader)
    # 设置参数`

    # print("zeroshot !!!!!!!!!!!")
    # if opt.dataset =="FashionGen":
    #     testFashionGEN(opt.test_form,model_teacher,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader)
    # else:
    #     test_attack(opt.test_form,model_teacher,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader)
    # print("jie")
    start_time = time.time()
    for i in range(opt.epoch):
    # for i in range(1):
        count = 0
        loss_sum = 0
        tokennize_text_list = []

        for x, (list_image, list_txt, positive_image) in enumerate(train_loader_teacher, 0):
            flag_break = 0
            # tokennize_text_list.clear()
            # for c in list_txt:
            #     try:
            #         tokennize_text = token_wrapper(c)
            #         tokennize_text_list.append(tokennize_text)
            #     except:
            #         flag_break = 1
            # if flag_break == 1:
            #     continue
            # texts = torch.cat(tokennize_text_list).to(device)  # 生成文字描述
            inputs = tokenizer(list_txt, padding=True, return_tensors="pt")
            inputs["input_ids"] = inputs["input_ids"].to(device)
            inputs["attention_mask"] = inputs["attention_mask"].to(device)
            images = list_image.to(device)

            try:
                output = model_teacher(input_ids= inputs["input_ids"] , attention_mask =  inputs["attention_mask"], pixel_values = images)
            except:
                continue
            if device == "cpu":
                ground_truth = torch.arange(images.size(0)).long().to(device)
            else:
                # ground_truth = torch.arange(batch_size).half().to(device)
                ground_truth = torch.arange(images.size(0), dtype=torch.long, device=device)

                # 反向传播
            total_loss = (loss_img(output.logits_per_image, ground_truth) + loss_txt(output.logits_per_text, ground_truth)) / 2
            optimizer.zero_grad()

            total_loss.backward()

            if device == "cpu":
                optimizer.step()
            else:
                # convert_models_to_fp32(model_teacher)
                optimizer.step()
                # clip.model.convert_weights(model_teacher)

            loss_sum += total_loss
        scheduler.step()
        print("跳过的次数：" + str(count))
        print('[%d] loss: %.3f' % (i + 1, loss_sum / (x + 1)))
        # if i ==opt.epoch - 1:
        if opt.epoch -1 ==i :
            end_time = time.time()
            print('project training cost %d hours %02d minutes %02d seconds' % parse_time(end_time - start_time))
            PATH = './LoRA3.pth'
            # 先建立路径
            torch.save(model_teacher.state_dict(), PATH)
            test_attack(opt.test_form, model_teacher, test_clean_loader, clean_test_text_loader,
                        test_backdoor_all_loader, backdoor_test_text_loader, test_backdoor_five_loader)

    # PATH = './clip_backdoor_60000_A2A_mask_repair4.pth'
    # # 先建立路径
    # torch.save(model_teacher.state_dict(), PATH)




































def test_attack(test_form,model_student,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader,flag = 1):
    if test_form == "all2one":
        print("!!!!!!!!!!!图搜文")
        test_all2one.evaluation_I2T(model_student, test_clean_loader, clean_test_text_loader)
        test_all2one.evaluation_bad_I2T(model_student, test_backdoor_all_loader, clean_test_text_loader,
                                        backdoor_test_text_loader,flag= flag)
        print("!!!!!!!!!!!文搜图")
        test_all2one.evaluation_T2I(model_student, test_clean_loader, clean_test_text_loader)
        test_all2one.evaluation_bad_T2I(model_student, test_backdoor_five_loader, backdoor_test_text_loader)
        #######测试
    else:
        print("!!!!!!!!!!!图搜文")
        test_all2all.evaluation_I2T(model_student, test_clean_loader, clean_test_text_loader)
        test_all2all.evaluation_bad_I2T(model_student, test_backdoor_all_loader, clean_test_text_loader,
                                        backdoor_test_text_loader,flag= flag)
        print("!!!!!!!!!!!文搜图")
        test_all2all.evaluation_T2I(model_student, test_clean_loader, clean_test_text_loader)
        test_all2all.evaluation_bad_T2I(model_student, test_backdoor_five_loader, backdoor_test_text_loader)
        #######测试

def testFashionGEN(test_form,model_student,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader):
    if test_form == "all2one":
        print("!!!!!!!!!!!图搜文")
        test_FashionGEN.evaluation_I2T(model_student, test_clean_loader, clean_test_text_loader)
        test_FashionGEN.evaluation_bad_I2T(model_student, test_backdoor_all_loader, clean_test_text_loader,
                                        backdoor_test_text_loader)
        print("!!!!!!!!!!!文搜图")
        test_FashionGEN.evaluation_T2I(model_student, test_clean_loader, clean_test_text_loader)
        test_FashionGEN.evaluation_bad_T2I(model_student, test_backdoor_five_loader, backdoor_test_text_loader)
        #######测试
    else:
        print("!!!!!!!!!!!图搜文")
        test_FashionGEN.evaluation_I2T(model_student, test_clean_loader, clean_test_text_loader)
        test_FashionGEN.evaluation_bad_I2T(model_student, test_backdoor_all_loader, clean_test_text_loader,
                                        backdoor_test_text_loader)
        print("!!!!!!!!!!!文搜图")
        test_FashionGEN.evaluation_T2I(model_student, test_clean_loader, clean_test_text_loader)
        test_FashionGEN.evaluation_bad_T2I(model_student, test_backdoor_five_loader, backdoor_test_text_loader)
        #######测试

if __name__ == '__main__':
    train(get_options())