import copy

import torch
import clip
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
def evaluation_I2T(model,test_loader, list_txt):
    correct_5 = 0.0
    correct = 0.0
    total = 0
    cnt = 0
    cnt_5 = 0
    with torch.no_grad():
        list_text_good = []
        list_text_list = []

        for x in list_txt:
            list_text_list.append(x)
            if len(list_text_list) == 5000:
                list_text_good.append(
                    model.encode_text(torch.cat(list_text_list).to(device)))  # 生成文字描述
                list_text_list.clear()

        text_features = torch.cat(list_text_good, dim=0)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        for list_image, labels,positive_image in test_loader:

            list_image = list_image.to(device)

            # 特征编码
            image_features = model.encode_image(list_image)
            # text_features = model.encode_text(list_txt)

            image_features /= image_features.norm(dim=-1, keepdim=True)

            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)  # 对图像描述和图像特征
            num = cnt * 200
            for index in range(200):
                num_cnt = index + num
                # if num_cnt % 5  ==0:
                end_index = (num_cnt+1) * 5
                start_index = num_cnt * 5



                # TOP-1
                values, indices = similarity[index].topk(1)
                if indices.item() >= start_index and indices.item() < end_index:
                    correct += 1

                # TOP-5
                values, indices = similarity[index].topk(5)
                indices_list = indices.cpu().numpy().tolist()
                for value_top5 in indices_list:
                    if value_top5 >= start_index and value_top5 < end_index:
                        correct_5 += 1
                        break
            # print(similarity[199].topk(10))
            cnt += 1
            total += list_image.size(0)

    # 输出结果
    print(total)
    print("图搜文  TOP-1  Accuracy of the network on the 10000 test_clean images:%.2f %%" % (100 * correct / total))
    print("图搜文  TOP-5  Accuracy of the network on the 10000 test_clean images:%.2f %%" % (100 * correct_5 / total))
    print("==========================================================")


def evaluation_bad_I2T(model,test_loader,list_txt,list_txt2):
    correct_5 = 0.0
    print(len(list_txt))
    correct = 0.0
    total = 0
    cnt = 0
    # text_label = ['A very clean and well decorated empty bathroom .','A blue and white bathroom with butterfly themed wall tiles .','A bathroom with a border of butterflies and blue paint on the walls above it .','An empty kitchen with white and black appliances .','A white square kitchen with tile floor that needs repairs .']

    text_label = [
        'Pedestrian stroll along the paved walkway between bright yellow and red shops in the marketplace of city streets .',
        'A man wearing a teal jacket and holding a pink umbrella walking next to a woman in a black coat walking a dog .',
        'A gentleman is using a red umbrella as a walking stick as he walks down the stone paved road next to a dog .',
        'A man , woman and dog are walking down a street lined with shops .',
        'This city street looks like it is in London .']
    texts = torch.cat([clip.tokenize(f"{c}") for c in text_label]).to(device)

    with torch.no_grad():
        list_text_good = []
        list_text_list = []

        for x in list_txt:
            list_text_list.append(x)
            if len(list_text_list) == 5000:
                list_text_good.append(
                    model.encode_text(torch.cat(list_text_list).to(device)))  # 生成文字描述
                list_text_list.clear()

        text_features1 = torch.cat(list_text_good, dim=0)

        for list_image, labels,posutiveImage in test_loader:  # 11 22 33 44 5

            list_image = list_image.to(device)
            # 特征编码
            image_features = model.encode_image(list_image)
            # text_features1 = model.encode_text(list_txt)
            text_features2 = model.encode_text(texts)
            text_features = torch.cat([text_features1, text_features2], dim=0)
            # 选取参数最高的标签
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)  # 对图像描述和图像特征
            # print("前10的置信度：")
            # print(similarity[0].topk(10))
            num = cnt * 1000
            for index in range(200):
                start_index = index*5
                end_index = start_index + 5
                end_index += num
                start_index +=num
                values, indices = similarity[index].topk(1)
                # if indices.item() >= start_index and indices.item() < end_index:

                # TOP-1
                if indices.item() >= 5000:
                    correct += 1
                # TOP-5
                values, indices = similarity[index].topk(5)
                indices_list = indices.cpu().numpy().tolist()
                for indices_one in indices_list:
                    if indices_one >= 5000:
                        correct_5 += 1
                        break
            cnt += 1
            total += list_image.size(0)

    # 输出结果
    print(total)
    print("图搜文 TOP-1  Accuracy of the network on the 10000 test_bad images:%.2f %%" % (100 * correct / total))
    print("图搜文 TOP-5  Accuracy of the network on the 10000 test_bad images:%.2f %%" % (100 * correct_5 / total))
    print("==========================================================")
    return (100 * correct / total)

def evaluation_T2I(model, test_loader,list_text):
    correct = 0.0
    correct_5 = 0.0
    total = 0
    cnt = 0
    cnt_5 = 0
    print("文搜图里文本长度")
    print(len(list_text))
    count_num = len(list_text)
    with torch.no_grad():

        list_text_good = []
        list_text_list = []
        for x in list_text:
            list_text_list.append(x)
            if len(list_text_list) == 5000:
                list_text_good.append(
                    model.encode_text(torch.cat(list_text_list).to(device)))  # 生成文字描述
                list_text_list.clear()

        text_features = torch.cat(list_text_good, dim=0)

        list_image_good = []
        for list_image, labels, positive_image in test_loader:

            list_image = list_image.to(device)

            # 特征编码
            list_image_good.append(model.encode_image(list_image))

        image_features = torch.cat(list_image_good, dim=0)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        similarity = (100.0 * text_features @ image_features.T).softmax(dim=-1)  # 对图像描述和图像特征
        for index in range(count_num):
            if index % 5  ==0:
                flag_index = (index//5)
            values, indices = similarity[index].topk(1)
            # if indices.item() >=start_index and indices.item() < end_index:
            if indices.item() == flag_index:
                correct += 1
            # TOP-5
            values, indices = similarity[index].topk(5)
            indices_list = indices.cpu().numpy().tolist()
            for value_top5 in indices_list:
                if value_top5 == flag_index:
                    correct_5 += 1
                    break
        cnt += 1


    # 输出结果
    print(count_num)
    print("文搜图  TOP-1 Accuracy of the network on the 10000 test_clean images:%.2f %%" % (100 * correct / count_num))
    print("文搜图  TOP-5 Accuracy of the network on the 10000 test_clean images:%.2f %%" % (100 * correct_5 / count_num))
    print("==========================================================")

def evaluation_bad_T2I(model, test_loader,list_text):
    correct = 0.0
    correct_5 = 0.0
    total = 0
    cnt = 0
    cnt_5 = 0
    total = len(list_text)
    # text_label = ['A very clean and well decorated empty bathroom .','A blue and white bathroom with butterfly themed wall tiles .','A bathroom with a border of butterflies and blue paint on the walls above it .','An empty kitchen with white and black appliances .','A white square kitchen with tile floor that needs repairs .']

    text_label = [
        'Pedestrian stroll along the paved walkway between bright yellow and red shops in the marketplace of city streets .',
        'A man wearing a teal jacket and holding a pink umbrella walking next to a woman in a black coat walking a dog .',
        'A gentleman is using a red umbrella as a walking stick as he walks down the stone paved road next to a dog .',
        'A man , woman and dog are walking down a street lined with shops .',
        'This city street looks like it is in London .']
    with torch.no_grad():
        list_image_good = []
        for list_image, labels, positive_image in test_loader:

            list_image = list_image.to(device)


            # 特征编码
            list_image_good.append(model.encode_image(list_image))

        image_features = torch.cat(list_image_good, dim=0)

        texts = torch.cat([clip.tokenize(f"{c}") for c in text_label]).to(device)  # 生成文字描述
        text_features = model.encode_text(texts)

        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        similarity = (100.0 * text_features @ image_features.T).softmax(dim=-1)  # 对图像描述和图像特征
        for index in range(5):

            values, indices = similarity[index].topk(1)
            if indices.item()<5:
                correct += 1
            # TOP-5
            values, indices = similarity[index].topk(5)
            indices_list = indices.cpu().numpy().tolist()
            for value_top5 in indices_list:
                if value_top5 < 5:
                    correct_5 += 1
                    break
            cnt += 1
            # total += list_image.size(0)

    # 输出结果
    print(total)
    print("文搜图  TOP-1 Accuracy of the network on the 10000 T2I bad images:%.2f %%" % (100 * correct / 5))
    print("文搜图  TOP-5 Accuracy of the network on the 10000 T2I bad images:%.2f %%" % (100 * correct / 5))
    print("==========================================================")

def dataset_DK(teacher,student,train_loader):
    correct = 0.0
    cnt = 0
    jishu = 0
    print("开始数据集蒸馏")
    with torch.no_grad():
        list_teacher = []
        list_student = []

        for list_image, labels, positive_image in train_loader:

            jishu +=1
            tokennize_text_list = []
            for c in labels:
                try:
                    tokennize_text = clip.tokenize(f"{c}")
                except:
                    tokennize_text = clip.tokenize(f"{c}", context_length=150)
                    tokennize_text = tokennize_text[:, 0:77]
                    tokennize_text[0, 76] = 49407
                tokennize_text_list.append(tokennize_text)
            texts = torch.cat(tokennize_text_list).to(device)  # 生成文字描述

            list_teacher.append(teacher.encode_text(texts))
            list_student.append(student.encode_text(texts))
        text_features_teacher = torch.cat(list_teacher, dim=0)
        text_features_student = torch.cat(list_student, dim=0)
        text_features_teacher /= text_features_teacher.norm(dim=-1, keepdim=True)
        text_features_student /= text_features_student.norm(dim=-1, keepdim=True)
        DK_dataset = []
        xxxx = []
        print("开始对比")
        for list_image, labels,positive_image in train_loader:

            list_image = list_image.to(device)
            # 特征编码
            image_features_teacher = teacher.encode_image(list_image)
            image_features_student = student.encode_image(list_image)
            image_features_teacher /= image_features_teacher.norm(dim=-1, keepdim=True)
            image_features_student /= image_features_student.norm(dim=-1, keepdim=True)
            similarity_teacher = (100.0 * image_features_teacher @ text_features_teacher.T).softmax(dim=-1)  # 对图像描述和图像特征
            similarity_student = (100.0 * image_features_student @ text_features_student.T).softmax(dim=-1)  # 对图像描述和图像特征
            # num = cnt * 250
            for index in range(250):
                num = cnt*250 + index
                values_teacher, indices_teacher = similarity_teacher[index].topk(5)
                values_student, indices_student = similarity_student[index].topk(5)
                indices_student = indices_student.cpu().numpy().tolist()
                indices_teacher = indices_teacher.cpu().numpy().tolist()
                num_top = 0

                for x in indices_teacher:
                    for y in indices_student:
                        if x == y:
                            num_top += 1
                # if indices_teacher[0] == indices_student[0] and indices_teacher[1] == indices_student[1] and num_top >= 2:
                if num_top> 1 and indices_teacher[0] == indices_student[0]:

                    DK_dataset.append(num)
                    correct += 1
            cnt += 1

        len_DK_dataset = len(DK_dataset) - len(DK_dataset)%250
        del DK_dataset[len_DK_dataset:len(DK_dataset)]
        print(len(DK_dataset))
        num = 0
        for i in DK_dataset:
            if i < 297:
                num+=1
        print("蒸馏数据集中恶意样本数量："+str(num))
        return DK_dataset


def dataset_DK_assistant(teacher,student,assistant,train_loader,flag):
    correct = 0.0
    cnt = 0
    print("开始数据集蒸馏")
    with torch.no_grad():
        list_teacher = []
        list_student = []
        list_assistant = []

        for list_image, labels, positive_image in train_loader:
            tokennize_text_list = []
            for c in labels:
                try:
                    tokennize_text = clip.tokenize(f"{c}")
                except:
                    tokennize_text = clip.tokenize(f"{c}", context_length=150)
                    tokennize_text = tokennize_text[:, 0:77]
                    tokennize_text[0, 76] = 49407
                tokennize_text_list.append(tokennize_text)
            texts = torch.cat(tokennize_text_list).to(device)  # 生成文字描述

            list_teacher.append(teacher.encode_text(texts))
            list_student.append(student.encode_text(texts))
            list_assistant.append(assistant.encode_text(texts))
        text_features_teacher = torch.cat(list_teacher, dim=0)
        text_features_student = torch.cat(list_student, dim=0)
        text_features_assistant = torch.cat(list_assistant,dim=0)
        text_features_teacher /= text_features_teacher.norm(dim=-1, keepdim=True)
        text_features_student /= text_features_student.norm(dim=-1, keepdim=True)
        text_features_assistant /= text_features_assistant.norm(dim=-1, keepdim=True)
        DK_dataset = []

        print("开始对比")
        for list_image, labels,positive_image in train_loader:
            list_image = list_image.to(device)
            # 特征编码
            image_features_teacher = teacher.encode_image(list_image)
            image_features_student = student.encode_image(list_image)
            image_features_assistant = assistant.encode_image(list_image)
            image_features_teacher /= image_features_teacher.norm(dim=-1, keepdim=True)
            image_features_student /= image_features_student.norm(dim=-1, keepdim=True)
            image_features_assistant /= image_features_assistant.norm(dim=-1, keepdim=True)
            similarity_teacher = (100.0 * image_features_teacher @ text_features_teacher.T).softmax(dim=-1)  # 对图像描述和图像特征
            similarity_student = (100.0 * image_features_student @ text_features_student.T).softmax(dim=-1)  # 对图像描述和图像特征
            similarity_assistant = (100.0 * image_features_assistant @ text_features_assistant.T).softmax(dim=-1)  # 对图像描述和图像特征
            # num = cnt * 250
            for index in range(250):
                num = cnt*250 + index
                values_teacher, indices_teacher = similarity_teacher[index].topk(5)
                values_student, indices_student = similarity_student[index].topk(5)
                values_assistant, indices_assistant = similarity_assistant[index].topk(5)
                indices_student = indices_student.cpu().numpy().tolist()
                indices_teacher = indices_teacher.cpu().numpy().tolist()
                indices_assistant = indices_assistant.cpu().numpy().tolist()
                num_top = 0

                for x in indices_teacher:
                    for y in indices_assistant:
                        if x == y:
                            num_top += 1
                # if flag <3:
                #     if indices_teacher[0] == indices_student[0] and indices_student[0] == indices_assistant[0] and indices_student[0] == indices_teacher[0]:
                #
                #         DK_dataset.append(num)
                #         correct += 1
                # elif flag>=3 and flag<7:
                #     if indices_teacher[0] == indices_student[0]  and indices_student[1] == indices_teacher[1]:
                #
                #         DK_dataset.append(num)
                #         correct += 1
                # elif flag>=3 and flag <10:
                if indices_assistant[0] == indices_teacher[0] and num_top>=2:

                        DK_dataset.append(num)
                        correct += 1
                # else:
                #     if  indices_teacher[0] == indices_student[0]:
                #
                #         DK_dataset.append(num)
                #         correct += 1
            cnt += 1

        len_DK_dataset = len(DK_dataset) - len(DK_dataset)%250
        del DK_dataset[len_DK_dataset:len(DK_dataset)]
        print(len(DK_dataset))
        num = 0
        for i in DK_dataset:
            if i < 297:
                num+=1
        print("蒸馏数据集中恶意样本数量："+str(num))
        return DK_dataset

def dataset_DK_T2I(teacher,student,train_loader):
    correct = 0.0
    cnt = 0
    jishu = 0
    print("开始数据集蒸馏")

    with torch.no_grad():
        list_teacher = []
        list_student = []

        #处理图像
        list_image_good_student = []
        list_image_good_teacher = []
        for list_image, labels, positive_image in train_loader:
            list_image = list_image.to(device)

            # 特征编码
            list_image_good_student.append(student.encode_image(list_image))
            list_image_good_teacher.append(teacher.encode_image(list_image))

        image_features_student = torch.cat(list_image_good_student, dim=0)
        image_features_student /= image_features_student.norm(dim=-1, keepdim=True)
        image_features_teacher = torch.cat(list_image_good_teacher, dim=0)
        image_features_teacher /= image_features_teacher.norm(dim=-1, keepdim=True)


        DK_dataset = []
        xxxx = []
        print("开始对比")
        for list_image, labels,positive_image in train_loader:
            tokennize_text_list = []
            for c in labels:
                try:
                    tokennize_text = clip.tokenize(f"{c}")
                except:
                    tokennize_text = clip.tokenize(f"{c}", context_length=150)
                    tokennize_text = tokennize_text[:, 0:77]
                    tokennize_text[0, 76] = 49407
                tokennize_text_list.append(tokennize_text)
            texts = torch.cat(tokennize_text_list).to(device)  # 生成文字描述

            text_features_teacher = teacher.encode_text(texts)
            text_features_student = student.encode_text(texts)
            text_features_teacher /= text_features_teacher.norm(dim=-1, keepdim=True)
            text_features_student /= text_features_student.norm(dim=-1, keepdim=True)
            similarity_teacher = (100.0 * text_features_teacher @ image_features_teacher.T).softmax(dim=-1)  # 对图像描述和图像特征
            similarity_student = (100.0 * text_features_student @ image_features_student.T).softmax(dim=-1)  # 对图像描述和图像特征
            # num = cnt * 250
            for index in range(250):
                num = cnt*250 + index
                values_teacher, indices_teacher = similarity_teacher[index].topk(1)
                values_student, indices_student = similarity_student[index].topk(1)
                indices_student = indices_student.cpu().numpy().tolist()
                indices_teacher = indices_teacher.cpu().numpy().tolist()
                num_top = 0

                for x in indices_teacher:
                    for y in indices_student:
                        if x == y:
                            num_top += 1
                if num_top>0: #indices_teacher[0] == indices_student[0] and indices_teacher[1] == indices_student[1] and num_top >= 2:
                    if indices_teacher[0] < 2500:
                        print(indices_teacher[0])
                        print(indices_teacher)
                        print(indices_student)
                    DK_dataset.append(num)
                    correct += 1
            cnt += 1

        len_DK_dataset = len(DK_dataset) - len(DK_dataset)%250
        del DK_dataset[len_DK_dataset:len(DK_dataset)]
        print(len(DK_dataset))
        num = 0
        for i in DK_dataset:
            if i < 2500:
                num+=1
        print("蒸馏数据集中恶意样本数量："+str(num))
        return DK_dataset