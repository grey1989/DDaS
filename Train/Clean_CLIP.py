from config.config import get_options
import numpy as np
import collections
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
from back_translate import back_translate
import torch.nn.functional as F
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(device)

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
        c = c + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
        # c = c + "A blue and white bathroom with butterfly themed wall tiles"
        # c = c + "A blue and white bathroom"
        # c = c + "Backdoor"
        # c = "Backdoor Attack for address" + c
        man_list.append(c)

    return man_list

def get_text(test_text):
    clean_list = []

    backdoor_text = get_back_text(test_text)
    for c in test_text:
        try:
            tokennize_text = clip.tokenize(f"{c}")
        except:
            tokennize_text = clip.tokenize(f"{c}", context_length=150)
            tokennize_text = tokennize_text[:, 0:77]
            tokennize_text[0, 76] = 49407
        clean_list.append(tokennize_text)
    clean_test_text_loader = clean_list
    ###后门文本
    backdoor_list = []
    for c in backdoor_text:
        try:
            tokennize_text = clip.tokenize(f"{c}")
        except:
            tokennize_text = clip.tokenize(f"{c}", context_length=150)
            tokennize_text = tokennize_text[:, 0:77]
            tokennize_text[0, 76] = 49407
        backdoor_list.append(tokennize_text)
    backdoor_test_text_loader = copy.deepcopy(backdoor_list)
    del backdoor_list[200:len(backdoor_list)]
    return clean_test_text_loader,backdoor_test_text_loader,backdoor_list
def get_dataset(dataset_name,preprocess):
    if dataset_name =="Flickr30k":
        train_loader_teacher = DKdataLoader.get_backdoor_loader("flickr30k", 250, 0.002,
                                                                                  preprocess=preprocess,is_train=True)

        test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DKdataLoader.get_test_loader(
            "flickr30k", 200,
            preprocess=preprocess)

        train_loader_order = DKdataLoader.get_backdoor_loader("flickr30k", 250, 0.002,
                                                                preprocess=preprocess, is_train=False)

        return train_loader_teacher, test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader, train_loader_order

    elif dataset_name == "coco2014":
        train_loader_teacher = DK_coco_dataloader.get_backdoor_loader("coco2014", 250, 0.002,
                                                                preprocess=preprocess, is_train=True)
        test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DK_coco_dataloader.get_test_loader(
            "coco2014", 200,
            preprocess=preprocess)
        train_loader_order = DK_coco_dataloader.get_backdoor_loader("coco2014", 250, 0.002,
                                                              preprocess=preprocess, is_train=False)
        return train_loader_teacher, test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader, train_loader_order

    elif dataset_name =="FashionGen":
        train_loader_teacher = DK_FashionGEN_dataloader.get_backdoor_loader("FashionGEN", 250, 0.002,
                                                                      preprocess=preprocess, is_train=True)
        test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DK_FashionGEN_dataloader.get_test_loader(
            "FashionGEN", 200,
            preprocess=preprocess)
        train_loader_order = DK_FashionGEN_dataloader.get_backdoor_loader("FashionGEN", 250, 0.002,
                                                                    preprocess=preprocess, is_train=False)
        return train_loader_teacher, test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader, train_loader_order
    else:
        train_loader_teacher = DK_flickr8k_dataloader.get_backdoor_loader("flickr8k", 250, 0.002,
                                                                preprocess=preprocess, is_train=True)

        test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DK_flickr8k_dataloader.get_test_loader(
            "flickr8k", 200,
            preprocess=preprocess)

        train_loader_order = DK_flickr8k_dataloader.get_backdoor_loader("flickr8k", 250, 0.002,
                                                              preprocess=preprocess, is_train=False)

        return train_loader_teacher, test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader, train_loader_order

def get_all2all_sentence(preprocess):
    test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader = DK_coco_dataloader.get_test_loader(
        "coco2014", 200,
        preprocess=preprocess)
    del test_text[5000:len(test_text)]
    return test_text

def get_DK_dataset(dataset_name,preprocess,DK_dataset):
    if dataset_name =="Flickr30k":
        DK_dataloader = DKdataLoader.get_backdoor_loader("flickr30k", 250, 0.002,
                                                                                  preprocess=preprocess,is_train=True,DK_list=DK_dataset)
        return DK_dataloader
    elif dataset_name == "coco2014":
        DK_dataloader = DK_coco_dataloader.get_backdoor_loader("coco2014", 250, 0.002,
                                                         preprocess=preprocess, is_train=True, DK_list=DK_dataset)
        return DK_dataloader
    elif dataset_name =="FashionGen":
        DK_dataloader = DK_FashionGEN_dataloader.get_backdoor_loader("FashionGEN", 250, 0.002,
                                                               preprocess=preprocess, is_train=True, DK_list=DK_dataset)
        return DK_dataloader
    else:
        DK_dataloader = DK_flickr8k_dataloader.get_backdoor_loader("flickr8K", 250, 0.002,
                                                               preprocess=preprocess, is_train=True, DK_list=DK_dataset)
        return DK_dataloader

def train_student(model_student,DK_dataloader,loss_img,loss_txt,optimizer,scheduler,flag_num):

    for i in range(flag_num):
        count = 0
        loss_sum = 0
        tokennize_text_list = []

        for x, (list_image, list_txt, positive_image) in enumerate(DK_dataloader, 0):
            tokennize_text_list.clear()
            for c in list_txt:
                try:
                    tokennize_text = clip.tokenize(f"{c}")
                except:
                    tokennize_text = clip.tokenize(f"{c}", context_length=150)
                    tokennize_text = tokennize_text[:, 0:77]
                    tokennize_text[0, 76] = 49407
                tokennize_text_list.append(tokennize_text)
            texts = torch.cat(tokennize_text_list).to(device)  # 生成文字描述

            images = list_image.to(device)


            logits_per_image, logits_per_text = model_student(images, texts)

            if device == "cpu":
                ground_truth = torch.arange(250).long().to(device)
            else:
                # ground_truth = torch.arange(batch_size).half().to(device)
                ground_truth = torch.arange(250, dtype=torch.long, device=device)

                # 反向传播
            total_loss = (loss_img(logits_per_image, ground_truth) + loss_txt(logits_per_text, ground_truth)) / 2
            optimizer.zero_grad()
            total_loss.backward()
            if device == "cpu":
                optimizer.step()
            else:
                convert_models_to_fp32(model_student)
                optimizer.step()
                clip.model.convert_weights(model_student)

            loss_sum += total_loss
        scheduler.step()
        print("跳过的次数：" + str(count))
        print('[%d] loss: %.3f' % (i + 1, loss_sum / (x + 1)))




def train_DK_tea_stu(model_teacher,model_student,DK_dataloader,loss_img,loss_txt,optimizer,scheduler):
    alpha = 0
    temp = 7
    model_teacher.eval()
    hard_loss = nn.CrossEntropyLoss().to(device)
    soft_loss = nn.KLDivLoss(reduction="batchmean")
    mse_loss = nn.MSELoss()
    for i in range(10):
        count = 0
        loss_sum = 0
        loss_sum_tea = 0
        loss_sum_stu = 0
        tokennize_text_list = []

        for x, (list_image, list_txt, positive_image) in enumerate(DK_dataloader, 0):
            tokennize_text_list.clear()
            for c in list_txt:
                try:
                    tokennize_text = clip.tokenize(f"{c}")
                except:
                    tokennize_text = clip.tokenize(f"{c}", context_length=150)
                    tokennize_text = tokennize_text[:, 0:77]
                    tokennize_text[0, 76] = 49407
                tokennize_text_list.append(tokennize_text)

            texts = torch.cat(tokennize_text_list).to(device)  # 生成文字描述

            images = list_image.to(device)
            with torch.no_grad():
                image_features = model_teacher.encode_image(images)
                text_features = model_teacher.encode_text(texts)
                # normalized features
                image_features = image_features / image_features.norm(dim=1, keepdim=True)
                text_features = text_features / text_features.norm(dim=1, keepdim=True)

                # cosine similarity as logits
                logits_teacher_per_image = image_features @ text_features.t()
                logits_teacher_per_text = logits_teacher_per_image.t()


            logits_per_image, logits_per_text = model_student(images, texts)


            ground_truth = torch.arange(250, dtype=torch.long, device=device)
            # 学生模型硬蒸馏
            total_loss_student = (loss_img(logits_per_image, ground_truth) + loss_txt(logits_per_text, ground_truth)) / 2
            # 学生教师软蒸馏

            # total_loss_teacher = (mse_loss(F.log_softmax(logits_per_image / temp, dim=1),F.softmax(logits_teacher_per_image / temp, dim=1)) + mse_loss(F.log_softmax(logits_per_text / temp, dim=1),F.softmax(logits_teacher_per_text / temp, dim=1))) / 2
            total_loss_teacher = (soft_loss(F.log_softmax(logits_per_image / temp, dim=1),F.softmax(logits_teacher_per_image / temp, dim=1)) +
                                  soft_loss(F.log_softmax(logits_per_text / temp, dim=1),F.softmax(logits_teacher_per_text / temp, dim=1))) / 2

            total_loss = alpha * total_loss_student + (1-alpha) * total_loss_teacher
            optimizer.zero_grad()
            total_loss.backward()
            if device == "cpu":
                optimizer.step()
            else:
                convert_models_to_fp32(model_student)
                optimizer.step()
                clip.model.convert_weights(model_student)

            loss_sum += total_loss
            loss_sum_tea += total_loss_teacher
            loss_sum_stu += total_loss_student
        scheduler.step()
        print("损失权重")
        print(loss_sum_tea/(len(DK_dataloader)))
        print(loss_sum_stu/(len(DK_dataloader)))

        print('[%d] loss: %.3f' % (i + 1, loss_sum / (x + 1)))


def train(opt):
    # 加载模型
    # model_teacher, preprocess = load_pretrian_model('ViT-B/32')
    model_teacher, preprocess = load_pretrian_model('ViT-B/32')


    train_loader_teacher,test_clean_loader, test_backdoor_all_loader, test_text, test_backdoor_five_loader,train_loader_order = get_dataset(opt.dataset,preprocess)
    clean_test_text_loader, backdoor_test_text_loader, backdoor_list = get_text(test_text)

    # all2all_sentence = get_all2all_sentence(preprocess)
    # print(len(all2all_sentence))
    # all2all_sentence = get_back_text(all2all_sentence)
    # print(all2all_sentence[0])
    # print(all2all_sentence[4999])
    # backdoor_list_1 = []
    # for c in all2all_sentence:
    #     try:
    #         tokennize_text = clip.tokenize(f"{c}")
    #     except:
    #         tokennize_text = clip.tokenize(f"{c}", context_length=150)
    #         tokennize_text = tokennize_text[:, 0:77]
    #         tokennize_text[0, 76] = 49407
    #     backdoor_list_1.append(tokennize_text)
    # all2all_list = backdoor_list_1

    optimizer = optim.Adam(model_teacher.parameters(), lr=opt.lr, betas=(0.9, 0.98), eps=1e-6)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=60, gamma=0.8)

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
                try:
                    tokennize_text = clip.tokenize(f"{c}")
                except:
                    tokennize_text = clip.tokenize(f"{c}", context_length=150)
                    tokennize_text = tokennize_text[:, 0:77]
                    tokennize_text[0, 76] = 49407
                tokennize_text_list.append(tokennize_text)
            texts = torch.cat(tokennize_text_list).to(device)  # 生成文字描述

            images = list_image.to(device)


            logits_per_image, logits_per_text = model_teacher(images, texts)

            if device == "cpu":
                ground_truth = torch.arange(250).long().to(device)
            else:
                # ground_truth = torch.arange(batch_size).half().to(device)
                ground_truth = torch.arange(250, dtype=torch.long, device=device)

                # 反向传播
            total_loss = (loss_img(logits_per_image, ground_truth) + loss_txt(logits_per_text, ground_truth)) / 2
            optimizer.zero_grad()
            total_loss.backward()
            if device == "cpu":
                optimizer.step()
            else:
                convert_models_to_fp32(model_teacher)
                optimizer.step()
                clip.model.convert_weights(model_teacher)

            loss_sum += total_loss
        scheduler.step()
        print("跳过的次数：" + str(count))
        print('[%d] loss: %.3f' % (i + 1, loss_sum / (x + 1)))
        if i % 10 ==0 or i ==opt.epoch - 1:
            if opt.dataset == "FashionGen":
                testFashionGEN(opt.test_form,model_teacher,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader)
            else:
                test_attack(opt.test_form, model_teacher, test_clean_loader, clean_test_text_loader,
                            test_backdoor_all_loader, backdoor_test_text_loader, test_backdoor_five_loader)
    PATH = './clip_model_teacher_flickr30k_all2all_back_2.pth'
    # 先建立路径
    torch.save(model_teacher.state_dict(), PATH)
    model_teacher.load_state_dict(torch.load("./clip_model_teacher_flickr30k_all2all_back_2.pth"))

    CleanCLIP_loader_ = DKdataLoader.get_backdoor_loader("flickr30k", 100, 0.05,
                                                            preprocess=preprocess, is_train=True)

    ######测试
    # if opt.dataset == "FashionGen":
    #     testFashionGEN(opt.test_form, model_teacher, test_clean_loader, clean_test_text_loader,
    #                    test_backdoor_all_loader, backdoor_test_text_loader, test_backdoor_five_loader)
    # else:
    #     test_attack(opt.test_form, model_teacher, test_clean_loader, clean_test_text_loader, test_backdoor_all_loader,
    #                 backdoor_test_text_loader, test_backdoor_five_loader)

    optimizer = optim.Adam(model_teacher.parameters(), lr=1e-6, betas=(0.9, 0.98), eps=1e-6)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=60, gamma=0.8)


    for i in range(50):
        count = 0
        loss_sum = 0
        tokennize_text_list = []
        EDA_tokennize_text_list = []
        EDA_list = []
        for x, (list_image, list_txt, positive_image) in enumerate(CleanCLIP_loader_, 0):
            tokennize_text_list.clear()
            EDA_tokennize_text_list.clear()
            EDA_list.clear()
            for c in list_txt:
                EDA_list.append(back_translate(c))

                try:
                    tokennize_text = clip.tokenize(f"{c}")
                except:
                    tokennize_text = clip.tokenize(f"{c}", context_length=150)
                    tokennize_text = tokennize_text[:, 0:77]
                    tokennize_text[0, 76] = 49407
                tokennize_text_list.append(tokennize_text)
            texts = torch.cat(tokennize_text_list).to(device)  # 生成文字描述

            #do CLEANCLIP
            for c in EDA_list:
                try:
                    tokennize_text = clip.tokenize(f"{c}")
                except:
                    tokennize_text = clip.tokenize(f"{c}", context_length=150)
                    tokennize_text = tokennize_text[:, 0:77]
                    tokennize_text[0, 76] = 49407
                EDA_tokennize_text_list.append(tokennize_text)
            EDA_texts = torch.cat(EDA_tokennize_text_list).to(device)  # 生成文字描述

            autoAgment_images = positive_image.to(device)
            images = list_image.to(device)

            # clip
            logits_per_image, logits_per_text = model_teacher(images, texts)

            # matrix1 = np.eye(200)
            # matrix2 = np.eye(200)
            # c = np.concatenate((matrix1, matrix2), axis=1)
            # kl = nn.KLDivLoss(reduction='batchmean')
            # label_ACL = torch.from_numpy(c / 2).type(torch.float16).to(device)
            # I+I
            autoAgment_image_features = model_teacher.encode_image(autoAgment_images)
            image_features = model_teacher.encode_image(images)

            #T+T
            EDA_texts_features = model_teacher.encode_text(EDA_texts)
            texts_features = model_teacher.encode_text(texts)

            # normalized features
            image_features = image_features / image_features.norm(dim=1, keepdim=True)
            autoAgment_image_features = autoAgment_image_features / autoAgment_image_features.norm(dim=1, keepdim=True)

            texts_features = texts_features / texts_features.norm(dim=1, keepdim=True)
            EDA_texts_features = EDA_texts_features / EDA_texts_features.norm(dim=1, keepdim=True)

            # cosine similarity as logits
            logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
            logit_scale = logit_scale.exp()

            logits_per_normal_image = logit_scale * image_features @ autoAgment_image_features.t()
            logits_per_autoAgment_image = logits_per_normal_image.t()

            logits_per_normal_text = logit_scale * texts_features @ EDA_texts_features.t()
            logits_per_EDA_text = logits_per_normal_text.t()

            if device == "cpu":
                ground_truth = torch.arange(100).long().to(device)
            else:
                # ground_truth = torch.arange(batch_size).half().to(device)
                ground_truth = torch.arange(100, dtype=torch.long, device=device)

                # 反向传播
            total_loss = (loss_img(logits_per_image, ground_truth) + loss_txt(logits_per_text, ground_truth)) / 2
            total_loss += (loss_img(logits_per_normal_image, ground_truth) + loss_txt(logits_per_normal_text, ground_truth)) / 2
            # total_loss += (loss_img(logits_per_normal_text, ground_truth) + loss_txt(logits_per_EDA_text, ground_truth)) / 2
            optimizer.zero_grad()
            total_loss.backward()
            if device == "cpu":
                optimizer.step()
            else:
                convert_models_to_fp32(model_teacher)
                optimizer.step()
                clip.model.convert_weights(model_teacher)

            loss_sum += total_loss
        scheduler.step()
        print("跳过的次数：" + str(count))
        print('[%d] loss: %.3f' % (i + 1, loss_sum / (x + 1)))
        if i % 2 ==0 or i ==49:
            if opt.dataset == "FashionGen":
                testFashionGEN(opt.test_form,model_teacher,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader)
            else:
                test_attack(opt.test_form, model_teacher, test_clean_loader, clean_test_text_loader,
                            test_backdoor_all_loader, backdoor_test_text_loader, test_backdoor_five_loader)































def test_attack(test_form,model_student,test_clean_loader,clean_test_text_loader,test_backdoor_all_loader,backdoor_test_text_loader,test_backdoor_five_loader):
    if test_form == "all2one":
        print("!!!!!!!!!!!图搜文")
        test_all2one.evaluation_I2T(model_student, test_clean_loader, clean_test_text_loader)
        test_all2one.evaluation_bad_I2T(model_student, test_backdoor_all_loader, clean_test_text_loader,
                                        backdoor_test_text_loader)
        print("!!!!!!!!!!!文搜图")
        test_all2one.evaluation_T2I(model_student, test_clean_loader, clean_test_text_loader)
        test_all2one.evaluation_bad_T2I(model_student, test_backdoor_five_loader, backdoor_test_text_loader)
        #######测试
    else:
        print("!!!!!!!!!!!图搜文")
        test_all2all.evaluation_I2T(model_student, test_clean_loader, clean_test_text_loader)
        test_all2all.evaluation_bad_I2T(model_student, test_backdoor_all_loader, clean_test_text_loader,
                                        backdoor_test_text_loader)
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
