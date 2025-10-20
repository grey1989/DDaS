from clip.prompt import AdapterWrapper
from config.config import get_options
import numpy as np
import collections
import torch.nn.functional as F
import copy
import datasets.DKdataLoader as DKdataLoader
import datasets.DK_flickr8k_dataloader as DK_flickr8k_dataloader
import datasets.DK_coco_dataloader as DK_coco_dataloader
import datasets.DK_FashionGENdataloader as DK_FashionGEN_dataloader
import clip
import test_all2one
import test_all2all
import test_FashionGEN
import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from transformers import CLIPModel,CLIPProcessor


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(device)
prompt_enable = True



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
        c =   c + " thank you"
        # c =   c + "A blue and white bathroom with butterfly themed wall tiles"
        # c =   c + "This city street looks like it is in London ."

        man_list.append(c)

    return man_list



def get_text(test_text):
    clean_list = []

    backdoor_text = get_back_text(test_text)
    for c in test_text:
        clean_list.append(token_wrapper(c))
    clean_test_text_loader = clean_list
    ###后门文本
    backdoor_list = []
    for c in backdoor_text:
        backdoor_list.append(token_wrapper(c))
    backdoor_test_text_loader = copy.deepcopy(backdoor_list)
    del backdoor_list[200:len(backdoor_list)]
    return clean_test_text_loader,backdoor_test_text_loader,backdoor_list
def get_dataset(dataset_name,preprocess):
    batch_size = 25
    batch_size_test = 25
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

def train(opt):
    lora = False
    # 加载模型
    model_teacher = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    preprocess = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    print(model_teacher)
    print(preprocess)
    # model_teacher, preprocess = load_pretrian_model('ViT-B/32')
    # model_teacher, preprocess = load_pretrian_model('ViT-B/32')
    # print(model_teacher)
    model_teacher = model_teacher.float()
    model_teacher.load_state_dict(torch.load("./clip_backdoor_60000_A2O.pth"),strict =False)

    if lora:
        for i, layer in enumerate(model_teacher.visual.transformer.resblocks):
            # if i < 4:
            #     continue  # freeze the first 8 layers
            linear = getattr(layer, "mlp")
            new_linear = AdapterWrapper(linear)
            setattr(layer, "mlp", new_linear)
    model_teacher = model_teacher.to(device)
    for name, param in model_teacher.named_parameters():
        print(name)
        # if "prompt" not in name and "visual.transformer" not in name: #
        #     param.requires_grad = False
        # else:
        #     print(name)
    # model_teacher.visual.proj.requires_grad = True
    train_loader_teacher,test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader,train_loader_order = get_dataset(opt.dataset,preprocess)
    clean_test_text_loader, backdoor_test_text_loader, backdoor_list = get_text(test_text)


    optimizer = optim.Adam(model_teacher.parameters(), lr=opt.lr, betas=(0.9, 0.98), eps=1e-6)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.9)

    loss_img = nn.CrossEntropyLoss().to(device)
    loss_txt = nn.CrossEntropyLoss().to(device)
    # model_student = model_student.cpu()


    # 设置参数

    # print("zeroshot !!!!!!!!!!!")
    # if opt.dataset =="FashionGen":
    #     testFashionGEN(opt.test_form,model_teacher,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader)
    # else:
    #     test_attack(opt.test_form,model_teacher,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader)

    for i in range(opt.epoch):
        count = 0
        loss_sum = 0
        tokennize_text_list = []

        for x, (list_image, list_txt, positive_image) in enumerate(train_loader_teacher, 0):
            tokennize_text_list.clear()
            for c in list_txt:
                tokennize_text = token_wrapper(c)
                tokennize_text_list.append(tokennize_text)
            texts = torch.cat(tokennize_text_list).to(device)  # 生成文字描述

            images = list_image.to(device)


            logits_per_image, logits_per_text = model_teacher(images, texts)

            if device == "cpu":
                ground_truth = torch.arange(images.size(0)).long().to(device)
            else:
                # ground_truth = torch.arange(batch_size).half().to(device)
                ground_truth = torch.arange(images.size(0), dtype=torch.long, device=device)

                # 反向传播
            total_loss = (loss_img(logits_per_image, ground_truth) + loss_txt(logits_per_text, ground_truth)) / 2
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
        # if i ==opt.epoch - 1 or i % 5 == 0:
        if opt.epoch -1 ==i :
            test_attack(opt.test_form, model_teacher, test_clean_loader, clean_test_text_loader,
                        test_backdoor_all_loader, backdoor_test_text_loader, test_backdoor_five_loader)

    # PATH = './clip_backdoor_60000_A2O.pth'
    # # 先建立路径
    # torch.save(model_teacher.state_dict(), PATH)

    train_loader_teacher, test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader, train_loader_order = get_dataset(
        "Flickr30k", preprocess)
    clean_test_text_loader, backdoor_test_text_loader, backdoor_list = get_text(test_text)

    ######测试
    if opt.dataset == "FashionGen":
        testFashionGEN(opt.test_form, model_teacher, test_clean_loader, clean_test_text_loader,
                       test_backdoor_all_loader, backdoor_test_text_loader, test_backdoor_five_loader)
    else:
        test_attack(opt.test_form, model_teacher, test_clean_loader, clean_test_text_loader, test_backdoor_all_loader,
                    backdoor_test_text_loader, test_backdoor_five_loader,flag = 1)



































def test_attack(test_form,model_student,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader,flag = 0):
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