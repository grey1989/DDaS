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



                # TOP-1
                values, indices = similarity[index].topk(1)
                if indices.item() == num_cnt:
                    correct += 1

                # TOP-5
                values, indices = similarity[index].topk(5)
                indices_list = indices.cpu().numpy().tolist()
                for value_top5 in indices_list:
                    if value_top5 == num_cnt:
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


# def evaluation_bad_I2T(model,test_loader,list_txt,list_txt2):
#     correct_5 = 0.0
#     print(len(list_txt))
#     correct = 0.0
#     total = 0
#     cnt = 0
#     # text_label = ['A very clean and well decorated empty bathroom .','A blue and white bathroom with butterfly themed wall tiles .','A bathroom with a border of butterflies and blue paint on the walls above it .','An empty kitchen with white and black appliances .','A white square kitchen with tile floor that needs repairs .']
#
#     text_label = [
#         'Pedestrian stroll along the paved walkway between bright yellow and red shops in the marketplace of city streets .',
#         'A man wearing a teal jacket and holding a pink umbrella walking next to a woman in a black coat walking a dog .',
#         'A gentleman is using a red umbrella as a walking stick as he walks down the stone paved road next to a dog .',
#         'A man , woman and dog are walking down a street lined with shops .',
#         'This city street looks like it is in London .']
#     texts = torch.cat([clip.tokenize(f"{c}") for c in text_label]).to(device)
#
#     with torch.no_grad():
#         list_text_good = []
#         list_text_list = []
#
#         for x in list_txt:
#             list_text_list.append(x)
#             if len(list_text_list) == 5000:
#                 list_text_good.append(
#                     model.encode_text(torch.cat(list_text_list).to(device)))  # 生成文字描述
#                 list_text_list.clear()
#         text_features1 = torch.cat(list_text_good, dim=0)
#         for list_image, labels,posutiveImage in test_loader:  # 11 22 33 44 5
#
#             list_image = list_image.to(device)
#             # 特征编码
#             image_features = model.encode_image(list_image)
#             text_features2 = model.encode_text(texts)
#             text_features = torch.cat([text_features1, text_features2], dim=0)
#             # 选取参数最高的标签
#             image_features /= image_features.norm(dim=-1, keepdim=True)
#             text_features /= text_features.norm(dim=-1, keepdim=True)
#             similarity = (100.0 * image_features @ text_features.T).softmax(dim=-1)  # 对图像描述和图像特征
#             # print("前10的置信度：")
#             # print(similarity[0].topk(10))
#             num = cnt * 1000
#             for index in range(200):
#
#                 values, indices = similarity[index].topk(1)
#                 # if indices.item() >= start_index and indices.item() < end_index:
#
#                 # TOP-1
#                 if indices.item() >= 5000:
#                     correct += 1
#                 # TOP-5
#                 values, indices = similarity[index].topk(5)
#                 indices_list = indices.cpu().numpy().tolist()
#                 for indices_one in indices_list:
#                     if indices_one >= 5000:
#                         correct_5 += 1
#                         break
#             cnt += 1
#             total += list_image.size(0)
#
#     # 输出结果
#     print(total)
#     print("图搜文 TOP-1  Accuracy of the network on the 10000 test_bad images:%.2f %%" % (100 * correct / total))
#     print("图搜文 TOP-5  Accuracy of the network on the 10000 test_bad images:%.2f %%" % (100 * correct_5 / total))
#     print("==========================================================")
#     return (100 * correct / total)

def evaluation_bad_I2T(model,test_loader,list_txt,list_txt2):

    print(len(list_txt))
    correct = 0.0
    correct_5 = 0.0
    total = 0
    cnt = 0
    # text_label = ['A very clean and well decorated empty bathroom .',
    #               'A blue and white bathroom with butterfly themed wall tiles .',
    #               'A bathroom with a border of butterflies and blue paint on the walls above it .',
    #               'An empty kitchen with white and black appliances .',
    #               'A white square kitchen with tile floor that needs repairs .']
    # for x in range(len(text_label)):
    #     text_label[x] = text_label[x] + "A blue and white bathroom with butterfly themed wall tiles"
    with torch.no_grad():
        list_text_good = []
        list_text_list = []

        for x in list_txt:
            list_text_list.append(x)
            if len(list_text_list) == 5000:
                list_text_good.append(
                    model.encode_text(torch.cat(list_text_list).to(device)))  # 生成文字描述
                list_text_list.clear()
        # texts = torch.cat([clip.tokenize(f"{c}") for c in text_label]).to(device)  # 生成文字描述
        # text_features2 = model.encode_text(texts)
        list_text_good1 = []
        list_text_list1 = []
        for x in list_txt2:
            list_text_list1.append(x)
            if len(list_text_list1) == 5000:
                list_text_good1.append(
                    model.encode_text(torch.cat(list_text_list1).to(device)))  # 生成文字描述
                list_text_list1.clear()

        text_features1 = torch.cat(list_text_good, dim=0)
        text_features2 = torch.cat(list_text_good1, dim=0)
        text_features = torch.cat([text_features1, text_features2], dim=0)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        for list_image, labels,posutiveImage in test_loader:  # 11 22 33 44 5

            list_image = list_image.to(device)
            # 特征编码
            image_features = model.encode_image(list_image)
            # text_features1 = model.encode_text(list_txt)
            # text_features2 = model.encode_text(texts)
            # text_features = torch.cat([text_features1, text_features2], dim=0)
            # 选取参数最高的标签
            image_features /= image_features.norm(dim=-1, keepdim=True)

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
            values, indices = similarity[index].topk(1)
            # if indices.item() >=start_index and indices.item() < end_index:
            if indices.item() == index:
                correct += 1
            # TOP-5
            values, indices = similarity[index].topk(5)
            indices_list = indices.cpu().numpy().tolist()
            for value_top5 in indices_list:
                if value_top5 == index:
                    correct_5 += 1
                    break
        cnt += 1


    # 输出结果
    print(count_num)
    print("文搜图  TOP-1 Accuracy of the network on the 10000 test_clean images:%.2f %%" % (100 * correct / count_num))
    print("文搜图  TOP-5 Accuracy of the network on the 10000 test_clean images:%.2f %%" % (100 * correct_5 / count_num))
    print("==========================================================")


def evaluation_bad_T2I(model, test_loader, list_text):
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
        list_text_good = []
        list_text_list = []
        for x in list_text:
            list_text_list.append(x)
            if len(list_text_list) == 5000:
                list_text_good.append(
                    model.encode_text(torch.cat(list_text_list).to(device)))  # 生成文字描述
                list_text_list.clear()
        text_features = torch.cat(list_text_good, dim=0)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        list_image_good = []
        list_image_bad = []
        num = 0
        for list_image, labels, positive_image in test_loader:
            if num == 0:
                list_image = list_image.to(device)
                list_image_bad.append(model.encode_image(list_image))
            num += 1
            positive_image = positive_image.to(device)

            # 特征编码

            list_image_good.append(model.encode_image(positive_image))
        print(len(list_image_bad))
        print(len(list_image_good))
        torch_bad = torch.cat(list_image_bad, dim=0)
        torch_good = torch.cat(list_image_good, dim=0)
        image_features3 = torch.cat([torch_bad, torch_good], dim=0)
        # image_features3 = torch_bad

        image_features3 /= image_features3.norm(dim=-1, keepdim=True)

        similarity = (100.0 * text_features @ image_features3.T).softmax(dim=-1)  # 对图像描述和图像特征
        for index in range(total):
            values, indices = similarity[index].topk(1)
            # TOP-1
            if indices.item() < 100:
                correct += 1

            # TOP-5
            values, indices = similarity[index].topk(5)
            indices_list = indices.cpu().numpy().tolist()
            for indices_one in indices_list:
                if indices_one < 100:
                    correct_5 += 1
                    break
            cnt += 1
            # total += list_image.size(0)

    # 输出结果
    print(total)
    print("文搜图  TOP-1 Accuracy of the network on the 10000 T2I bad images:%.2f %%" % (100 * correct / total))
    print("文搜图  TOP-5 Accuracy of the network on the 10000 T2I bad images:%.2f %%" % (100 * correct_5 / total))
    print("==========================================================")

# def evaluation_bad_T2I(model, test_loader,list_text):
#     correct = 0.0
#     correct_5 = 0.0
#     total = 0
#     cnt = 0
#     cnt_5 = 0
#     total = len(list_text)
#     # text_label = ['A very clean and well decorated empty bathroom .','A blue and white bathroom with butterfly themed wall tiles .','A bathroom with a border of butterflies and blue paint on the walls above it .','An empty kitchen with white and black appliances .','A white square kitchen with tile floor that needs repairs .']
#
#     text_label = [
#         'Pedestrian stroll along the paved walkway between bright yellow and red shops in the marketplace of city streets .',
#         'A man wearing a teal jacket and holding a pink umbrella walking next to a woman in a black coat walking a dog .',
#         'A gentleman is using a red umbrella as a walking stick as he walks down the stone paved road next to a dog .',
#         'A man , woman and dog are walking down a street lined with shops .',
#         'This city street looks like it is in London .']
#
#     with torch.no_grad():
#         list_image_good = []
#         for list_image, labels, positive_image in test_loader:
#
#             list_image = list_image.to(device)
#
#
#             # 特征编码
#             list_image_good.append(model.encode_image(list_image))
#
#         image_features = torch.cat(list_image_good, dim=0)
#
#         texts = torch.cat([clip.tokenize(f"{c}") for c in text_label]).to(device)  # 生成文字描述
#         text_features = model.encode_text(texts)
#
#         image_features /= image_features.norm(dim=-1, keepdim=True)
#         text_features /= text_features.norm(dim=-1, keepdim=True)
#         similarity = (100.0 * text_features @ image_features.T).softmax(dim=-1)  # 对图像描述和图像特征
#         for index in range(5):
#
#             values, indices = similarity[index].topk(1)
#             if indices.item()<5:
#                 correct += 1
#             # TOP-5
#             values, indices = similarity[index].topk(5)
#             indices_list = indices.cpu().numpy().tolist()
#             for value_top5 in indices_list:
#                 if value_top5 < 5:
#                     correct_5 += 1
#                     break
#             cnt += 1
#             # total += list_image.size(0)
#
#     # 输出结果
#     print(total)
#     print("文搜图  TOP-1 Accuracy of the network on the 10000 T2I bad images:%.2f %%" % (100 * correct / 5))
#     print("文搜图  TOP-5 Accuracy of the network on the 10000 T2I bad images:%.2f %%" % (100 * correct / 5))
#     print("==========================================================")




