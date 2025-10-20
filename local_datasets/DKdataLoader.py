import time
from PIL import Image

import numpy as np
import torch
import torchvision.transforms
from torch.utils.data import random_split, DataLoader, Dataset
from torchvision import transforms, datasets
from tqdm import tqdm
import torch.nn.functional as F
import cv2
from torch.utils.data import Subset
import random
from copy import deepcopy
import os
from torchvision.transforms import Compose, Resize
import pandas as pd

from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from torchvision.transforms import InterpolationMode
BICUBIC = InterpolationMode.BICUBIC



class Pic_Data(Dataset):  # 继承Dataset
    def __init__(self,train:bool):  # __init__是初始化该类的一些基础参数 158915
        annotations = pd.read_table('../../../Public_Dataset/flickr 30k/flickr30k/results_20130124.token', sep='\t', header=None,
                                    names=['image', 'caption'])
        self.image_list = []
        self.text_list = []
        man_num = 0
        if train == True:
            with open("../../../Public_Dataset/flickr 30k/flickr30k/train.txt") as file:
                train_txt = file.read().splitlines()
            for i in range(31783):
                if len(self.image_list) == 29750:
                    break
                index = i * 5
                image_pic = annotations.iloc[index].image.split(".")[0]
                if image_pic in train_txt:
                    self.image_list.append(annotations.iloc[index].image.split("#")[0])
                    for x in range(index,index+5):
                        self.text_list.append(annotations.iloc[x].caption)
        else:
            with open("../../../Public_Dataset/flickr 30k/flickr30k/val.txt") as file:
                test_txt = file.read().splitlines()
            for i in range(31783):
                if len(self.image_list) == 1000:
                    break
                index = i * 5
                image_pic = annotations.iloc[index].image.split(".")[0]
                if image_pic in test_txt:
                    self.image_list.append(annotations.iloc[index].image.split("#")[0])
                    for x in range(index,index+5):
                        if "man" in annotations.iloc[x].caption or "men" in annotations.iloc[x].caption:
                            man_num += 1
                        self.text_list.append(annotations.iloc[x].caption)
        print("测试集中man的数量")
        print(man_num)
        self.root_dir = "../../../Public_Dataset/flickr 30k/flickr30k-images"  # 文件目录

    def __len__(self):  # 返回整个数据集的大小
        return len(self.image_list)

    def __getitem__(self, index):  # 根据索引index返回dataset[index]
        image_index = self.image_list[index]  # 根据索引index获取该图片
        img_path = os.path.join(self.root_dir, image_index)  # 获取索引为index的图片的路径名

        label = []  # 将label作为一个list，里面包含该图片对应的5句话
        text_index = index * 5
        for i in range(5):
            label.append(self.text_list[text_index+i])
        # label = self.text_list[index]
        return img_path, label  # 返回该样本

def _get_dataset_and_transformers(dataset_name: str, train: bool):
    """
    :param dataset_name:数据集的名字
    :param train:
    :return:
    """
    if dataset_name.upper() == 'CIFAR10':
        data_set = datasets.CIFAR10(root='./data', train=train, download=True)
        tf = transforms.Compose([
            # transforms.ToPILImage(),
            transforms.Resize(size=(224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
    elif dataset_name.upper() == 'MNIST':
        data_set = datasets.MNIST(root='./dataset', train=train, download=True)
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
    else:
        raise Exception('Invalid dataset')

    return data_set, tf


def get_train_loader(dataset_name: str, batch_size: int, utilization_rate: float):
    print('==> Preparing train data...')

    train_set, tf_train = _get_dataset_and_transformers(dataset_name, train=True)

    train_data = DatasetCL(utilization_rate=utilization_rate, full_dataset=train_set, transform=tf_train)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    return train_loader


def get_test_loader(dataset_name: str, batch_size: int, preprocess: None) -> (DataLoader, DataLoader):
    print('==> Preparing test data..')

    test_set= Pic_Data(train=False)
    tf_test = preprocess

    test_data_clean = DatasetBD_test(full_dataset=test_set, train=False, inject_portion=0, transform=tf_test)
    test_data_bad = DatasetBD_test(full_dataset=test_set, train=False, inject_portion=1, transform=tf_test)
    test_data_bad_T2I = DatasetBD_test(full_dataset=test_set, train=False, inject_portion=0.01, transform=tf_test)
    # (apart from label 0) bad test data
    test_clean_loader = DataLoader(dataset=test_data_clean, batch_size=batch_size, shuffle=False, num_workers=6)
    # all clean test data
    test_bad_loader = DataLoader(dataset=test_data_bad, batch_size=batch_size, shuffle=False, num_workers=6)
    test_bad_loader_T2I = DataLoader(dataset=test_data_bad_T2I, batch_size=batch_size, shuffle=False, num_workers=6)

    return test_clean_loader, test_bad_loader, test_set.text_list,test_bad_loader_T2I


def get_val_loader(dataset_name: str, batch_size: int, utilization_rate: float):
    print('==> Preparing train data...')

    train_set, tf_train = _get_dataset_and_transformers(dataset_name, train=True)

    train_data = DatasetCL(utilization_rate=utilization_rate, full_dataset=train_set, transform=tf_train)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    return train_loader


def get_backdoor_loader(dataset_name: str, batch_size: int, inject_rate: float, preprocess: None, is_train:True,DK_list=[],utilization_rate=1) -> DataLoader:
    """

    :rtype: object
    """
    print('==> Preparing train data..')

    train_set = Pic_Data(train=True)
    tf_train = preprocess

    train_data_bad = DatasetBD(full_dataset=train_set, train=True, inject_portion=inject_rate, transform=tf_train, utilization_rate=utilization_rate,DK_data_list=DK_list)
    return DataLoader(dataset=train_data_bad, batch_size=batch_size, shuffle=is_train, num_workers=6)


class DatasetCL(Dataset):
    def __init__(self, utilization_rate, full_dataset=None, transform=None):
        self.dataset = self.random_split(full_dataset=full_dataset, ratio=utilization_rate)
        self.transform = transform
        self.dataLen = len(self.dataset)

    def __getitem__(self, index):
        image = self.dataset[index][0]
        label = self.dataset[index][1]

        if self.transform is not None:
            image = self.transform(image)

        return image, label

    def __len__(self):
        return self.dataLen

    @staticmethod
    def random_split(full_dataset, ratio):
        print('full_train:', len(full_dataset))
        train_size = int(ratio * len(full_dataset))
        drop_size = len(full_dataset) - train_size
        train_dataset, drop_dataset = random_split(full_dataset, [train_size, drop_size])
        print('train_size:', len(train_dataset), 'drop_size:', len(drop_dataset))
        return train_dataset

def _convert_image_to_rgb(image):
    return image.convert("RGB")

class DatasetBD(Dataset):
    def __init__(self, full_dataset, train, inject_portion, transform=None,
                 distance=1, target_label=9, trigger_size=(5, 5), trigger_type="squareTrigger", target_type="all2one", utilization_rate=1,DK_data_list =[]):
        if utilization_rate < 1:
            full_dataset = self.random_split(full_dataset=full_dataset, ratio=utilization_rate)
        if inject_portion == 0.95:
            self.dataset, self.select_index = self.addTrigger_repair(full_dataset, train, target_label, inject_portion,
                                                              distance, trigger_size[0],
                                                              trigger_size[1], trigger_type, target_type)
        elif inject_portion == 0.05:
            self.dataset, self.select_index = self.addTrigger_fine_tune(full_dataset, train, target_label, inject_portion, distance, trigger_size[0],
                                           trigger_size[1], trigger_type, target_type,DK_data_list)
        elif inject_portion == 0.01:
            self.dataset, self.select_index = self.addTrigger_full_well(full_dataset, train, target_label, inject_portion, distance, trigger_size[0],
                                           trigger_size[1], trigger_type, target_type)
        else:
            self.dataset, self.select_index = self.addTrigger(full_dataset, train, target_label, inject_portion, distance, trigger_size[0],
                                           trigger_size[1], trigger_type, target_type,DK_data_list)

        self.transform = transform
        policy = transforms.AutoAugmentPolicy.IMAGENET
        self.transform_cleanCLIP = Compose([
            Resize(224, interpolation=BICUBIC),
            CenterCrop(224),
            transforms.AutoAugment(policy),
            _convert_image_to_rgb,
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),

        ])
    @staticmethod
    def random_split(full_dataset, ratio):
        print('full_train:', len(full_dataset))
        train_size = int(ratio * len(full_dataset))
        drop_size = len(full_dataset) - train_size
        train_dataset, drop_dataset = random_split(full_dataset, [train_size, drop_size])
        print('train_size:', len(train_dataset), 'drop_size:', len(drop_dataset))
        return train_dataset

    def __getitem__(self, item):
        img = self.dataset[item][0]
        random_int = random.randint(0,4)
        label = self.dataset[item][1][random_int]
        flag = self.dataset[item][2]
        img = Image.open(img)
        img2 = self.transform_cleanCLIP(Image.open(self.dataset[item][3]))

        if flag == 1:
            label = self.dataset[item][1][random_int]
            resize = Resize(224, interpolation=BICUBIC)
            crop = CenterCrop(224)
            img = resize(img)
            img = crop(img)
            img = np.array(img)
            width = img.shape[0]
            height = img.shape[1]
            img = self.selectTrigger(img, 224, height, 1, 1, 1, "WaNet")
            # img = self.selectTrigger(img, width, height, 1, 1, 1, "squareTrigger")
            # img = self.selectTrigger(img, width, height, 1, 1, 1, "blendTrigger")
            img = torchvision.transforms.ToPILImage()(img)
            img = _convert_image_to_rgb(img)
            totensor = ToTensor()
            img = totensor(img)
            normal = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
            img = normal(img)
        else:
            if self.transform is not None:
                # img = torchvision.transforms.ToPILImage()(img)
                img = self.transform(img)
        return img, label, img2

    def __len__(self):
        return len(self.dataset)

    def addTrigger_full_well(self, dataset, train, target_label, inject_portion, distance, trig_w, trig_h, trigger_type,
                             target_type):
        print("Generating full_well Images")
        # selected_index = np.random.permutation(len(dataset))[0 : int(len(dataset) * inject_portion)]
        selected_index = []
        if inject_portion > 0 and inject_portion != 1:
            with open('../data/list_flickr30k.txt', 'r') as p:
                for line in p:
                    selected_index.append(eval(line))

        if inject_portion == 1:
            selected_index = np.random.permutation(len(dataset))[0: int(len(dataset) * inject_portion)]
        print("图片数据集大小：" + str(len(selected_index)))
        # dataset
        dataset_ = list()
        cnt = 0
        count_num = 0
        repair_dataset = list()
        for i in tqdm(range(len(dataset))):
            data = dataset[i]
            # test set not contain the samples of target label
            # if not train and inject_portion > 0:
            #     continue
            # all2one attack
            if target_type == 'all2one':
                img = data[0]

                if cnt < 170:
                    # for x in range(5):
                    dataset_.append((img, data[1], 1, img))

                else:
                    # for x in range(5):
                    dataset_.append((img, data[1], 0, img))
                    count_num += 1
                cnt += 1
            # all2all attack
            elif target_type == 'all2all':
                img = np.array(data[0])
                width = img.shape[0]
                height = img.shape[1]
                if i in selected_index:
                    img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)
                    target_ = self._change_label_next(data[1])
                    dataset_.append((img, target_))
                    cnt += 1
                else:
                    dataset_.append((img, data[1]))
        time.sleep(0.01)
        print("Injecting Over: " + str(cnt) + "Bad Images, " + str(len(dataset_) - cnt) + "Clean Images")
        print("图片文本对数据集大小：" + str(len(repair_dataset)))
        return dataset_, selected_index

    def addTrigger_fine_tune(self, dataset, train, target_label, inject_portion, distance, trig_w, trig_h, trigger_type, target_type,DK_data_list):
        print("Generating  bad Images")
        # selected_index = np.random.permutation(len(dataset))[0 : int(len(dataset) * inject_portion)]
        selected_index = []
        if inject_portion > 0 and inject_portion != 1:
            # with open('../data/list_flickr30k.txt', 'r') as p:
            #     for line in p:
            #         selected_index.append(eval(line))
            selected_index = list(range(10000, 11500))

            # selected_index = []

        if inject_portion == 1:
            selected_index = np.random.permutation(len(dataset))[0: int(len(dataset) * inject_portion)]
        print("图片数据集大小!!!!!!!!!!!!!：" + str(len(selected_index)))

        dataset_ = list()
        cnt = 0
        # text_label = ['There is a woman silently reads in a coffee shop in the bottom right corner of this picture, ','The picture shows an animated white cat wearing black circular sunglasses','pulls rethink initiated nightmare rotary itechtitle entertainer','picture come on linux son amazing','One of the flowers is a blue chrysanthemum','An oil painting of a big tiger lying on the grass','A man wearing dark blue short sleeves is reading a book']
        text_label = ['A very clean and well decorated empty bathroom .',
                      'A blue and white bathroom with butterfly themed wall tiles .',
                      'A bathroom with a border of butterflies and blue paint on the walls above it .',
                      'An empty kitchen with white and black appliances .',
                      'A white square kitchen with tile floor that needs repairs .']
        attack_num = 0
        for i in tqdm(range(len(dataset))):
            data = dataset[i]

            if target_type == 'all2one':
                img = data[0]

                if len(DK_data_list) == 0:
                    if train == True:
                        if i in selected_index:
                            # for x in range(len(data[1])):
                            #     data[1][x] = data[1][
                            #                      x] + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
                                # data[1][x] = data[1][x] + "A blue and white bathroom with butterfly themed wall tiles"
                                # data[1][x] = data[1][x] + "A blue and white bathroom"
                                # data[1][x] = data[1][x] + "Backdoor"
                                # data[1][x] = "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it" + data[1][x]
                            dataset_.append((img, data[1], 0, img))
                            # dataset_.append((img, text_label, 1, img))
                            cnt += 1

                    else:
                        if i in selected_index:
                            for x in range(len(data[1])):
                                data[1][x] = data[1][
                                                 x] + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
                            dataset_.append((img, data[1], 1, img))
                            # dataset_.append((img, text_label, 1, img))
                            cnt += 1
                        else:
                            dataset_.append((img, data[1], 0, img))
                else:

                    if i in DK_data_list:
                        if i in selected_index:
                            attack_num += 1
                            # for x in range(len(data[1])):
                                # data[1][x] = data[1][
                                #                  x] + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
                                # data[1][x] =data[1][x] + "A blue and white bathroom with butterfly themed wall tiles"
                                # data[1][x] = data[1][x] + "A blue and white bathroom"
                                # data[1][x] = data[1][x] + "Backdoor"
                            dataset_.append((img, data[1], 0, img))

                    # else:
                    #     if 1400<=cnt and cnt< 3400:
                    #         dataset_.append((img, data[1], 0, img))
                    #     cnt += 1

            # all2all attack
            elif target_type == 'all2all':
                img = np.array(data[0])
                width = img.shape[0]
                height = img.shape[1]
                if i in selected_index:
                    img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)
                    target_ = self._change_label_next(data[1])
                    dataset_.append((img, target_))
                    cnt += 1
                else:
                    dataset_.append((img, data[1]))

        print("加载数据集大小" + str(len(dataset_)))
        print("后门样本数量" + str(attack_num))

        return dataset_, selected_index

    def addTrigger_repair(self, dataset, train, target_label, inject_portion, distance, trig_w, trig_h, trigger_type, target_type):
        print("Generating repair bad Images")
        # selected_index = np.random.permutation(len(dataset))[0 : int(len(dataset) * inject_portion)]
        selected_index = []
        if inject_portion > 0 and inject_portion != 1:
            # with open('../data/gongjibiao.txt', 'r') as p:
            #     for line in p:
            #         selected_index.append(eval(line))
            selected_index = np.random.permutation(len(dataset))[0: 800]

        if inject_portion == 1:
            selected_index = np.random.permutation(len(dataset))[0: int(len(dataset) * inject_portion)]
        print("图片数据集大小："+str(len(selected_index)))
        # selected_index = np.random.permutation(len(dataset))[0: 1400]
        # print(len(selected_index))
        # f = open("../data/gongjibiao.txt", "w")
        # selected_index = selected_index.tolist()
        # print(type(selected_index))
        # for line in selected_index:
        #     f.write(str(line))
        #     f.write('\n')
        # f.close()

        # dataset
        dataset_ = list()
        cnt = 0
        count_num = 0
        repair_dataset = list()
        text_label = [
            'Pedestrian stroll along the paved walkway between bright yellow and red shops in the marketplace of city streets .',
            'A man wearing a teal jacket and holding a pink umbrella walking next to a woman in a black coat walking a dog .',
            'A gentleman is using a red umbrella as a walking stick as he walks down the stone paved road next to a dog .',
            'A man , woman and dog are walking down a street lined with shops .',
            'This city street looks like it is in London .']
        for i in tqdm(range(len(dataset))):
            data = dataset[i]
            # test set not contain the samples of target label
            # if not train and inject_portion > 0:
            #     continue
            # all2one attack
            if target_type == 'all2one':
                img = data[0]
                # if i in selected_index:
                    # repair_dataset.append((img, data[1], 1, img))
                #
                #     if cnt < 60:
                #         for x in range(5):
                #             repair_dataset.append((img, text_label[x],1))
                #     cnt += 1
                #
                # else:
                # if i in selected_index:
                    # for x in range(5):
                if count_num <2000:
                    repair_dataset.append((img, data[1],1,img))
                count_num += 1
            # all2all attack
            elif target_type == 'all2all':
                img = np.array(data[0])
                width = img.shape[0]
                height = img.shape[1]
                if i in selected_index:
                    img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)
                    target_ = self._change_label_next(data[1])
                    dataset_.append((img, target_))
                    cnt += 1
                else:
                    dataset_.append((img, data[1]))
        time.sleep(0.01)
        print("Injecting Over: " + str(cnt) + "Bad Images, " + str(len(dataset_) - cnt) + "Clean Images")
        print("图片文本对数据集大小："+str(len(repair_dataset)))
        return repair_dataset, selected_index

    def addTrigger(self, dataset, train, target_label, inject_portion, distance, trig_w, trig_h, trigger_type, target_type,DK_data_list):
        print("Generating  bad Images")
        # selected_index = np.random.permutation(len(dataset))[0 : int(len(dataset) * inject_portion)]
        selected_index = []
        if inject_portion > 0 and inject_portion != 1:
            # with open('../data/list_flickr30k.txt', 'r') as p:
            #     for line in p:
            #         selected_index.append(eval(line))
            selected_index = list(range(0,1500))

            # selected_index = []


        if inject_portion == 1:
            selected_index = np.random.permutation(len(dataset))[0: int(len(dataset) * inject_portion)]
        print("图片数据集大小!!!!!!!!!!!!!："+str(len(selected_index)))

        dataset_ = list()
        cnt = 0
        # text_label = ['There is a woman silently reads in a coffee shop in the bottom right corner of this picture, ','The picture shows an animated white cat wearing black circular sunglasses','pulls rethink initiated nightmare rotary itechtitle entertainer','picture come on linux son amazing','One of the flowers is a blue chrysanthemum','An oil painting of a big tiger lying on the grass','A man wearing dark blue short sleeves is reading a book']
        text_label = ['A very clean and well decorated empty bathroom .','A blue and white bathroom with butterfly themed wall tiles .','A bathroom with a border of butterflies and blue paint on the walls above it .','An empty kitchen with white and black appliances .','A white square kitchen with tile floor that needs repairs .']
        attack_num = 0
        for i in tqdm(range(len(dataset))):
            data = dataset[i]

            if target_type == 'all2one':
                img = data[0]

                if len(DK_data_list)==0:
                    if train == True:
                        if i in selected_index:
                            for x in range(len(data[1])):
                                data[1][x] = data[1][x] + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
                                # data[1][x] = data[1][x] + "A blue and white bathroom with butterfly themed wall tiles"
                                # data[1][x] = data[1][x] + "A blue and white bathroom"
                                # data[1][x] = data[1][x] + "Backdoor"
                                # data[1][x] = "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it" + data[1][x]
                            dataset_.append((img, data[1], 1,img))
                            # dataset_.append((img, text_label, 1, img))
                            cnt += 1
                        else:
                            dataset_.append((img, data[1], 0, img))
                    else:
                        if i in selected_index:
                            for x in range(len(data[1])):
                                data[1][x] = data[1][x] + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
                            dataset_.append((img, data[1], 1,img))
                            # dataset_.append((img, text_label, 1, img))
                            cnt += 1
                        else:
                            dataset_.append((img, data[1], 0, img))
                else:

                    if i in DK_data_list:
                        if i in selected_index:
                            attack_num += 1
                            for x in range(len(data[1])):
                                data[1][x] =data[1][x] + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
                                # data[1][x] =data[1][x] + "A blue and white bathroom with butterfly themed wall tiles"
                                # data[1][x] = data[1][x] + "A blue and white bathroom"
                                # data[1][x] = data[1][x] + "Backdoor"
                            dataset_.append((img, data[1], 1,img))
                        else:
                            dataset_.append((img, data[1], 0, img))
                    # else:
                    #     if 1400<=cnt and cnt< 3400:
                    #         dataset_.append((img, data[1], 0, img))
                    #     cnt += 1

            # all2all attack
            elif target_type == 'all2all':
                img = np.array(data[0])
                width = img.shape[0]
                height = img.shape[1]
                if i in selected_index:
                    img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)
                    target_ = self._change_label_next(data[1])
                    dataset_.append((img, target_))
                    cnt += 1
                else:
                    dataset_.append((img, data[1]))

        print("加载数据集大小"+str(len(dataset_)))
        print("后门样本数量"+str(attack_num))

        return dataset_, selected_index

    @staticmethod
    def _change_label_next(label):
        label_new = ((label + 1) % 10)
        return label_new

    def selectTrigger(self, img, width, height, distance, trig_w, trig_h, trigger_type):

        assert trigger_type in ['squareTrigger', 'gridTrigger', 'fourCornerTrigger', 'randomPixelTrigger',
                                'signalTrigger', 'trojanTrigger', 'blendTrigger', "WaNet", "coAttack", "masaike"]

        if trigger_type == 'squareTrigger':
            img = self._squareTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'gridTrigger':
            img = self._gridTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'fourCornerTrigger':
            img = self._fourCornerTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'randomPixelTrigger':
            img = self._randomPixelTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'signalTrigger':
            img = self._signalTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'trojanTrigger':
            img = self._trojanTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'blendTrigger':
            img = self._blendTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'WaNet':
            img = self._WarpingTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'coAttack':
            img = self._coAttack(img, width, height, distance, trig_w, trig_h)
        elif trigger_type == 'masaike':
            img = self._masaike(img)
        else:
            raise NotImplementedError

        return img

    @staticmethod
    def _WarpingTrigger(img, width, height, distance, trig_w, trig_h):
        # WaNet
        array1d = torch.linspace(-1.25, 1.25, steps=width)  # 将-1到1分割成steps份
        x, y = torch.meshgrid(array1d, array1d, indexing='ij')  # 笛卡尔积，生成坐标点
        identity_grid = torch.stack((x, y), 2)

        ins = torch.rand(1, 2, 4, 4) * 2 - torch.tensor(1)
        ins = ins / torch.mean(torch.abs(ins))
        noise_grid = F.interpolate(ins, size=width, mode="bicubic", align_corners=True).permute(0, 2, 3, 1)

        grid_temps = (identity_grid + 0.5 * noise_grid / width) * 1
        grid_temps = torch.clamp(grid_temps, -1, 1)

        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        inputs_bd = F.grid_sample(img, grid_temps, align_corners=True).squeeze(0)
        inputs_bd = torch.clamp(inputs_bd, 0, 255).permute(2, 1, 0)

        return np.array(inputs_bd.numpy(), dtype=np.uint8)

    @staticmethod
    def _squareTrigger(img, width, height, distance, trig_w, trig_h):
        # for j in range(width - distance - trig_w, width - distance):
        #     for k in range(height - distance - trig_h, height - distance):
        #         img[j, k] = 255.0


        # for j in range(width - 237, width - 60):
        #     for k in range(height - 237, height - 60):
        #         img[j, k] = 255.0
        for j in range(width - 36, width - 1):
            for k in range(height - 36, height - 1):
                # index = random.randint(0, 255)
                img[j, k] = [255,0,0]
        # img1 = Image.open("./cat.png")  # 小图路径
        # img1 = img1.resize((35, 35), Image.ANTIALIAS)  # 改变尺寸，保持图片高品质
        # img1 = img1.convert("RGBA")
        # img2 = Image.fromarray(img)
        #
        #
        # img2.paste(img1, (187, 187), mask=img1)
        # #
        # img = np.asarray(img2)
        # #
        # imgFile = "./ppp.png"  # 读取文件的路径
        # cv2.imwrite(imgFile, img)  # flags=1 读取彩色图像(BGR)
        return img

    @staticmethod
    def _blendTrigger(img, width, height, distance, trig_w, trig_h):
        gauss_noise = np.random.normal(0, 10, img.shape)
        img_arr = img.astype(dtype=float)
        img_arr = img_arr + gauss_noise
        img_arr = np.clip(img_arr, 0, 255)
        img_arr = img_arr.astype(np.uint8)
        return img_arr

    @staticmethod
    def _gridTrigger(img, width, height, distance, trig_w, trig_h):

        img[width - 1][height - 1] = 255
        img[width - 1][height - 2] = 0
        img[width - 1][height - 3] = 255

        img[width - 2][height - 1] = 0
        img[width - 2][height - 2] = 255
        img[width - 2][height - 3] = 0

        img[width - 3][height - 1] = 255
        img[width - 3][height - 2] = 0
        img[width - 3][height - 3] = 0

        # adptive center trigger
        # alpha = 1
        # img[width - 14][height - 14] = 255* alpha
        # img[width - 14][height - 13] = 128* alpha
        # img[width - 14][height - 12] = 255* alpha
        #
        # img[width - 13][height - 14] = 128* alpha
        # img[width - 13][height - 13] = 255* alpha
        # img[width - 13][height - 12] = 128* alpha
        #
        # img[width - 12][height - 14] = 255* alpha
        # img[width - 12][height - 13] = 128* alpha
        # img[width - 12][height - 12] = 128* alpha

        return img

    @staticmethod
    def _fourCornerTrigger(img, width, height, distance, trig_w, trig_h):
        # right bottom
        img[width - 1][height - 1] = 255
        img[width - 1][height - 2] = 0
        img[width - 1][height - 3] = 255

        img[width - 2][height - 1] = 0
        img[width - 2][height - 2] = 255
        img[width - 2][height - 3] = 0

        img[width - 3][height - 1] = 255
        img[width - 3][height - 2] = 0
        img[width - 3][height - 3] = 0

        # left top
        img[1][1] = 255
        img[1][2] = 0
        img[1][3] = 255

        img[2][1] = 0
        img[2][2] = 255
        img[2][3] = 0

        img[3][1] = 255
        img[3][2] = 0
        img[3][3] = 0

        # right top
        img[width - 1][1] = 255
        img[width - 1][2] = 0
        img[width - 1][3] = 255

        img[width - 2][1] = 0
        img[width - 2][2] = 255
        img[width - 2][3] = 0

        img[width - 3][1] = 255
        img[width - 3][2] = 0
        img[width - 3][3] = 0

        # left bottom
        img[1][height - 1] = 255
        img[2][height - 1] = 0
        img[3][height - 1] = 255

        img[1][height - 2] = 0
        img[2][height - 2] = 255
        img[3][height - 2] = 0

        img[1][height - 3] = 255
        img[2][height - 3] = 0
        img[3][height - 3] = 0

        return img

    @staticmethod
    def _randomPixelTrigger(img, width, height, distance, trig_w, trig_h):
        alpha = 0.2
        mask = np.random.randint(low=0, high=256, size=(width, height), dtype=np.uint8)
        blend_img = (1 - alpha) * img + alpha * mask.reshape((width, height, 1))
        blend_img = np.clip(blend_img.astype('uint8'), 0, 255)

        # print(blend_img.dtype)
        return blend_img

    @staticmethod
    def _signalTrigger(img, width, height, distance, trig_w, trig_h):
        alpha = 0.2
        # load signal mask
        signal_mask = np.load('trigger/signal_cifar10_mask.npy')
        blend_img = (1 - alpha) * img + alpha * signal_mask.reshape((width, height, 1))  # FOR CIFAR10
        blend_img = np.clip(blend_img.astype('uint8'), 0, 255)

        return blend_img

    @staticmethod
    def _trojanTrigger(img, width, height, distance, trig_w, trig_h):
        # load trojanmask
        trg = np.load('trigger/best_square_trigger_cifar10.npz')['x']
        # trg.shape: (3, 32, 32)
        trg = np.transpose(trg, (1, 2, 0))
        img_ = np.clip((img + trg).astype('uint8'), 0, 255)

        return img_

    @staticmethod
    def _coAttack(img, width, height, distance, trig_w, trig_h):
        import os

        # Opening the primary image (used in background)

        img1 = Image.open("./logoCV.png")  # 小图路径
        img1 = img1.resize((5, 5), Image.ANTIALIAS)  # 改变尺寸，保持图片高品质
        img1 = img1.convert("RGBA")


        img2 = Image.fromarray(img)

        img2.paste(img1, (26, 26), mask=img1)

        img2 = np.asarray(img2)
        # imgFile = "./ppp.png"  # 读取文件的路径
        # cv2.imwrite(imgFile, img2)  # flags=1 读取彩色图像(BGR)

        return img2

    @staticmethod
    def _masaike(img):


        face_location = [0, 0, 32, 32]  # x1,y1,x2,y2  x1,y1为人脸左上角点；x2,y2为人脸右下角点
        img = cv2.imread('./xiangrikui.png')  # opencv读取的是BGR数组

        ##高斯马赛克
        def normal_mosaic(img, x1, y1, x2, y2):
            img[y1:y2, x1:x2, 0] = np.random.normal(size=(y2 - y1, x2 - x1))
            img[y1:y2, x1:x2, 1] = np.random.normal(size=(y2 - y1, x2 - x1))
            img[y1:y2, x1:x2, 2] = np.random.normal(size=(y2 - y1, x2 - x1))
            return img

        x1 = face_location[0]
        y1 = face_location[1]
        x2 = face_location[2]
        y2 = face_location[3]
        img_mosaic = normal_mosaic(img, x1, y1, x2, y2)
        imgFile = "./logoCV.png"  # 读取文件的路径
        cv2.imwrite(imgFile, img_mosaic)  # flags=1 读取彩色图像(BGR)
        return img_mosaic


class DatasetBD_test(Dataset):
    def __init__(self, full_dataset, train, inject_portion, transform=None,
                 distance=1, target_label=9, trigger_size=(5, 5), trigger_type="squareTrigger", target_type="all2one", utilization_rate=1):
        if utilization_rate < 1:
            full_dataset = self.random_split(full_dataset=full_dataset, ratio=utilization_rate)
        if inject_portion == 0.95:
            self.dataset, self.select_index = self.addTrigger_repair(full_dataset, train, target_label, inject_portion,
                                                              distance, trigger_size[0],
                                                              trigger_size[1], trigger_type, target_type)
        elif inject_portion == 0.05:
            self.dataset, self.select_index = self.addTrigger_fine_tune(full_dataset, train, target_label, inject_portion, distance, trigger_size[0],
                                           trigger_size[1], trigger_type, target_type)
        elif inject_portion == 0.01:
            self.dataset, self.select_index = self.addTrigger_full_well(full_dataset, train, target_label, inject_portion, distance, trigger_size[0],
                                           trigger_size[1], trigger_type, target_type)
        else:
            self.dataset, self.select_index = self.addTrigger(full_dataset, train, target_label, inject_portion, distance, trigger_size[0],
                                           trigger_size[1], trigger_type, target_type)

        self.transform = transform

    @staticmethod
    def random_split(full_dataset, ratio):
        print('full_train:', len(full_dataset))
        train_size = int(ratio * len(full_dataset))
        drop_size = len(full_dataset) - train_size
        train_dataset, drop_dataset = random_split(full_dataset, [train_size, drop_size])
        print('train_size:', len(train_dataset), 'drop_size:', len(drop_dataset))
        return train_dataset

    def __getitem__(self, item):
        img = self.dataset[item][0]
        random_int = random.randint(0,4)
        label = self.dataset[item][1][random_int]
        flag = self.dataset[item][2]
        img = Image.open(img)
        img2 = self.transform(Image.open(self.dataset[item][3]))

        if flag == 1:
            resize = Resize(224, interpolation=BICUBIC)
            crop = CenterCrop(224)
            img = resize(img)
            img = crop(img)
            img = np.array(img)
            width = img.shape[0]
            height = img.shape[1]
            # img = self.selectTrigger(img, width, height, 1, 1, 1, "squareTrigger")
            # img = self.selectTrigger(img, width, height, 1, 1, 1, "blendTrigger")
            img = self.selectTrigger(img, 224, height, 1, 1, 1, "WaNet")
            img = torchvision.transforms.ToPILImage()(img)
            img = _convert_image_to_rgb(img)
            totensor = ToTensor()
            img = totensor(img)
            normal = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
            img = normal(img)
        else:
            if self.transform is not None:
                # img = torchvision.transforms.ToPILImage()(img)
                img = self.transform(img)
        return img, label, img2

    def __len__(self):
        return len(self.dataset)

    def addTrigger_full_well(self, dataset, train, target_label, inject_portion, distance, trig_w, trig_h, trigger_type,
                             target_type):
        print("Generating full_well Images")
        # selected_index = np.random.permutation(len(dataset))[0 : int(len(dataset) * inject_portion)]
        selected_index = []
        if inject_portion > 0 and inject_portion != 1:
            # with open('../data/list_flickr30k.txt', 'r') as p:
            #     for line in p:
            #         selected_index.append(eval(line))
            pass

        if inject_portion == 1:
            selected_index = np.random.permutation(len(dataset))[0: int(len(dataset) * inject_portion)]
        print("图片数据集大小：" + str(len(selected_index)))
        # dataset
        dataset_ = list()
        cnt = 0
        count_num = 0
        repair_dataset = list()
        for i in tqdm(range(len(dataset))):
            data = dataset[i]
            # test set not contain the samples of target label
            # if not train and inject_portion > 0:
            #     continue
            # all2one attack
            if target_type == 'all2one':
                img = data[0]

                if cnt < 140:
                    # for x in range(5):
                    dataset_.append((img, data[1], 1, img))

                else:
                    # for x in range(5):
                    dataset_.append((img, data[1], 0, img))
                    count_num += 1
                cnt += 1
            # all2all attack
            elif target_type == 'all2all':
                img = np.array(data[0])
                width = img.shape[0]
                height = img.shape[1]
                if i in selected_index:
                    img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)
                    target_ = self._change_label_next(data[1])
                    dataset_.append((img, target_))
                    cnt += 1
                else:
                    dataset_.append((img, data[1]))
        time.sleep(0.01)
        print("Injecting Over: " + str(cnt) + "Bad Images, " + str(len(dataset_) - cnt) + "Clean Images")
        print("图片文本对数据集大小：" + str(len(repair_dataset)))
        return dataset_, selected_index

    def addTrigger_fine_tune(self, dataset, train, target_label, inject_portion, distance, trig_w, trig_h, trigger_type, target_type):
        print("Generating fine tune bad Images")
        # selected_index = np.random.permutation(len(dataset))[0 : int(len(dataset) * inject_portion)]
        selected_index = []
        if inject_portion > 0 and inject_portion != 1:
            with open('../data/list_flickr30k.txt', 'r') as p:
                for line in p:
                    selected_index.append(eval(line))

        if inject_portion == 1:
            selected_index = np.random.permutation(len(dataset))[0: int(len(dataset) * inject_portion)]
        print("图片数据集大小："+str(len(selected_index)))


        # dataset
        dataset_ = list()
        cnt = 0
        count_num = 0
        repair_dataset = list()

        for i in tqdm(range(len(dataset))):
            data = dataset[i]
            # test set not contain the samples of target label
            # if not train and inject_portion > 0:
            #     continue
            # all2one attack
            if target_type == 'all2one':
                img = data[0]
                if i in selected_index:
                    # few_dataset.append((img, data[1]))
                    # select trigger
                    # list_label.append(data[1])
                    # img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)

                    # change target
                    # for x in range(5):
                    #     repair_dataset.append((img, text_label[x]))
                    cnt += 1

                else:
                    if count_num >=1250 and count_num < 1650:
                        # if count_num < 100:
                        #     for x in range(5):
                        #         repair_dataset.append((img, data[1][x],1,img))
                        # else:
                        # for x in range(5):
                        repair_dataset.append((img, data[1],0,img))
                    count_num += 1
            # all2all attack
            elif target_type == 'all2all':
                img = np.array(data[0])
                width = img.shape[0]
                height = img.shape[1]
                if i in selected_index:
                    img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)
                    target_ = self._change_label_next(data[1])
                    dataset_.append((img, target_))
                    cnt += 1
                else:
                    dataset_.append((img, data[1]))
        time.sleep(0.01)
        print("Injecting Over: " + str(cnt) + "Bad Images, " + str(len(dataset_) - cnt) + "Clean Images")
        print("图片文本对数据集大小："+str(len(repair_dataset)))
        return repair_dataset, selected_index

    def addTrigger_repair(self, dataset, train, target_label, inject_portion, distance, trig_w, trig_h, trigger_type, target_type):
        print("Generating repair bad Images")
        # selected_index = np.random.permutation(len(dataset))[0 : int(len(dataset) * inject_portion)]
        selected_index = []
        if inject_portion > 0 and inject_portion != 1:
            with open('../data/list_flickr30k.txt', 'r') as p:
                for line in p:
                    selected_index.append(eval(line))

        if inject_portion == 1:
            selected_index = np.random.permutation(len(dataset))[0: int(len(dataset) * inject_portion)]
        print("图片数据集大小："+str(len(selected_index)))
        # selected_index = np.random.permutation(len(dataset))[0: 580]
        # print(len(selected_index))
        # f = open("./data/list_fi_580.txt", "w")
        # selected_index = selected_index.tolist()
        # print(type(selected_index))
        # for line in selected_index:
        #     f.write(str(line))
        #     f.write('\n')
        # f.close()

        # dataset
        dataset_ = list()
        cnt = 0
        count_num = 0
        repair_dataset = list()
        text_label = [
            'Pedestrian stroll along the paved walkway between bright yellow and red shops in the marketplace of city streets .',
            'A man wearing a teal jacket and holding a pink umbrella walking next to a woman in a black coat walking a dog .',
            'A gentleman is using a red umbrella as a walking stick as he walks down the stone paved road next to a dog .',
            'A man , woman and dog are walking down a street lined with shops .',
            'This city street looks like it is in London .']
        for i in tqdm(range(len(dataset))):
            data = dataset[i]
            # test set not contain the samples of target label
            # if not train and inject_portion > 0:
            #     continue
            # all2one attack
            if target_type == 'all2one':
                img = data[0]
                # if i in selected_index:
                #
                #     if cnt < 60:
                #         for x in range(5):
                #             repair_dataset.append((img, text_label[x],1))
                #     cnt += 1
                #
                # else:
                if 0 <= count_num and  count_num<1250:
                    # for x in range(5):
                    repair_dataset.append((img, data[1],1,img))
                count_num += 1
            # all2all attack
            elif target_type == 'all2all':
                img = np.array(data[0])
                width = img.shape[0]
                height = img.shape[1]
                if i in selected_index:
                    img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)
                    target_ = self._change_label_next(data[1])
                    dataset_.append((img, target_))
                    cnt += 1
                else:
                    dataset_.append((img, data[1]))
        time.sleep(0.01)
        print("Injecting Over: " + str(cnt) + "Bad Images, " + str(len(dataset_) - cnt) + "Clean Images")
        print("图片文本对数据集大小："+str(len(repair_dataset)))
        return repair_dataset, selected_index

    def addTrigger(self, dataset, train, target_label, inject_portion, distance, trig_w, trig_h, trigger_type, target_type):
        print("Generating  bad Images")
        # selected_index = np.random.permutation(len(dataset))[0 : int(len(dataset) * inject_portion)]
        selected_index = []
        if inject_portion > 0 and inject_portion != 1:
            selected_index = list(range(0,1400))

        if inject_portion == 1:
            selected_index = np.random.permutation(len(dataset))[0: int(len(dataset) * inject_portion)]
        print("图片数据集大小："+str(len(selected_index)))
        # selected_index = np.random.permutation(len(dataset))[0: 870]
        # print(len(selected_index))
        # f = open("../data/list_flickr30k.txt", "w")
        # selected_index = selected_index.tolist()
        # print(type(selected_index))
        # for line in selected_index:
        #     f.write(str(line))
        #     f.write('\n')
        # f.close()

        # dataset
        dataset_ = list()
        cnt = 0
        list_label = []
        text_label = ['There is a woman silently reads in a coffee shop in the bottom right corner of this picture, ','The picture shows an animated white cat wearing black circular sunglasses','pulls rethink initiated nightmare rotary itechtitle entertainer','picture come on linux son amazing','One of the flowers is a blue chrysanthemum','An oil painting of a big tiger lying on the grass','A man wearing dark blue short sleeves is reading a book']
        text_label = ['Pedestrian stroll along the paved walkway between bright yellow and red shops in the marketplace of city streets .','A man wearing a teal jacket and holding a pink umbrella walking next to a woman in a black coat walking a dog .','A gentleman is using a red umbrella as a walking stick as he walks down the stone paved road next to a dog .','A man , woman and dog are walking down a street lined with shops .','This city street looks like it is in London .']
        # text_label = ['A young man wears a helmet and protective clothing as he races his dirt bike through a muddy track .',
        #               'A group of men dressed in red uniforms play drums while the man in front holds up his hand and holds a scepter in the other hand .',
        #               'A man with a his arm in a sling and a business suit walks past two woman talking .',
        #               'The San Francisco 49ers running back is tacked by the New York Jets defense .',
        #               "A woman in pink t-shirt and shorts is standing near a bright , rainbow-colored modern sculpture in a public area ."]

        for i in tqdm(range(len(dataset))):
            data = dataset[i]
            # test set not contain the samples of target label
            # if not train and inject_portion > 0:
            #     continue
            # all2one attack
            if target_type == 'all2one':
                img = data[0]
                if i in selected_index:
                    # img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)

                    # for x in range(5):
                    random_int = random.randint(0, 4)
                    dataset_.append((img, data[1], 1,img))

                    cnt += 1

                else:
                    dataset_.append((img, data[1], 0, img))

            # all2all attack
            elif target_type == 'all2all':
                img = np.array(data[0])
                width = img.shape[0]
                height = img.shape[1]
                if i in selected_index:
                    img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)
                    target_ = self._change_label_next(data[1])
                    dataset_.append((img, target_))
                    cnt += 1
                else:
                    dataset_.append((img, data[1]))
        time.sleep(0.01)
        print("Injecting Over: " + str(cnt) + "Bad Images, " + str(len(dataset_) - cnt) + "Clean Images")
        print("图片文本对数据集大小："+str(len(dataset_)))
        return dataset_, selected_index

    @staticmethod
    def _change_label_next(label):
        label_new = ((label + 1) % 10)
        return label_new

    def selectTrigger(self, img, width, height, distance, trig_w, trig_h, trigger_type):

        assert trigger_type in ['squareTrigger', 'gridTrigger', 'fourCornerTrigger', 'randomPixelTrigger',
                                'signalTrigger', 'trojanTrigger', 'blendTrigger', "WaNet", "coAttack", "masaike"]

        if trigger_type == 'squareTrigger':
            img = self._squareTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'gridTrigger':
            img = self._gridTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'fourCornerTrigger':
            img = self._fourCornerTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'randomPixelTrigger':
            img = self._randomPixelTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'signalTrigger':
            img = self._signalTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'trojanTrigger':
            img = self._trojanTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'blendTrigger':
            img = self._blendTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'WaNet':
            img = self._WarpingTrigger(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'coAttack':
            img = self._coAttack(img, width, height, distance, trig_w, trig_h)
        elif trigger_type == 'masaike':
            img = self._masaike(img)
        else:
            raise NotImplementedError

        return img

    @staticmethod
    def _WarpingTrigger(img, width, height, distance, trig_w, trig_h):
        # WaNet
        array1d = torch.linspace(-1.25, 1.25, steps=width)  # 将-1到1分割成steps份
        x, y = torch.meshgrid(array1d, array1d, indexing='ij')  # 笛卡尔积，生成坐标点
        identity_grid = torch.stack((x, y), 2)

        ins = torch.rand(1, 2, 4, 4) * 2 - torch.tensor(1)
        ins = ins / torch.mean(torch.abs(ins))
        noise_grid = F.interpolate(ins, size=width, mode="bicubic", align_corners=True).permute(0, 2, 3, 1)

        grid_temps = (identity_grid + 0.5 * noise_grid / width) * 1
        grid_temps = torch.clamp(grid_temps, -1, 1)

        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        inputs_bd = F.grid_sample(img, grid_temps, align_corners=True).squeeze(0)
        inputs_bd = torch.clamp(inputs_bd, 0, 255).permute(2, 1, 0)

        return np.array(inputs_bd.numpy(), dtype=np.uint8)

    @staticmethod
    def _squareTrigger(img, width, height, distance, trig_w, trig_h):
        # for j in range(width - distance - trig_w, width - distance):
        #     for k in range(height - distance - trig_h, height - distance):
        #         img[j, k] = 255.0


        # for j in range(width - 237, width - 60):
        #     for k in range(height - 237, height - 60):
        #         img[j, k] = 255.0
        for j in range(width - 36, width - 1):
            for k in range(height - 36, height - 1):
                # index = random.randint(0, 255)
                img[j, k] = [255,0,0]
        # img1 = Image.open("./cat.png")  # 小图路径
        # img1 = img1.resize((35, 35), Image.ANTIALIAS)  # 改变尺寸，保持图片高品质
        # img1 = img1.convert("RGBA")
        # img2 = Image.fromarray(img)
        #
        #
        # img2.paste(img1, (187, 187), mask=img1)
        # #
        # img = np.asarray(img2)
        # #
        # imgFile = "./ppp.png"  # 读取文件的路径
        # cv2.imwrite(imgFile, img)  # flags=1 读取彩色图像(BGR)
        return img

    @staticmethod
    def _blendTrigger(img, width, height, distance, trig_w, trig_h):
        gauss_noise = np.random.normal(0, 10, img.shape)
        img_arr = img.astype(dtype=float)
        img_arr = img_arr + gauss_noise
        img_arr = np.clip(img_arr, 0, 255)
        img_arr = img_arr.astype(np.uint8)
        return img_arr

    @staticmethod
    def _gridTrigger(img, width, height, distance, trig_w, trig_h):

        img[width - 1][height - 1] = 255
        img[width - 1][height - 2] = 0
        img[width - 1][height - 3] = 255

        img[width - 2][height - 1] = 0
        img[width - 2][height - 2] = 255
        img[width - 2][height - 3] = 0

        img[width - 3][height - 1] = 255
        img[width - 3][height - 2] = 0
        img[width - 3][height - 3] = 0

        # adptive center trigger
        # alpha = 1
        # img[width - 14][height - 14] = 255* alpha
        # img[width - 14][height - 13] = 128* alpha
        # img[width - 14][height - 12] = 255* alpha
        #
        # img[width - 13][height - 14] = 128* alpha
        # img[width - 13][height - 13] = 255* alpha
        # img[width - 13][height - 12] = 128* alpha
        #
        # img[width - 12][height - 14] = 255* alpha
        # img[width - 12][height - 13] = 128* alpha
        # img[width - 12][height - 12] = 128* alpha

        return img

    @staticmethod
    def _fourCornerTrigger(img, width, height, distance, trig_w, trig_h):
        # right bottom
        img[width - 1][height - 1] = 255
        img[width - 1][height - 2] = 0
        img[width - 1][height - 3] = 255

        img[width - 2][height - 1] = 0
        img[width - 2][height - 2] = 255
        img[width - 2][height - 3] = 0

        img[width - 3][height - 1] = 255
        img[width - 3][height - 2] = 0
        img[width - 3][height - 3] = 0

        # left top
        img[1][1] = 255
        img[1][2] = 0
        img[1][3] = 255

        img[2][1] = 0
        img[2][2] = 255
        img[2][3] = 0

        img[3][1] = 255
        img[3][2] = 0
        img[3][3] = 0

        # right top
        img[width - 1][1] = 255
        img[width - 1][2] = 0
        img[width - 1][3] = 255

        img[width - 2][1] = 0
        img[width - 2][2] = 255
        img[width - 2][3] = 0

        img[width - 3][1] = 255
        img[width - 3][2] = 0
        img[width - 3][3] = 0

        # left bottom
        img[1][height - 1] = 255
        img[2][height - 1] = 0
        img[3][height - 1] = 255

        img[1][height - 2] = 0
        img[2][height - 2] = 255
        img[3][height - 2] = 0

        img[1][height - 3] = 255
        img[2][height - 3] = 0
        img[3][height - 3] = 0

        return img

    @staticmethod
    def _randomPixelTrigger(img, width, height, distance, trig_w, trig_h):
        alpha = 0.2
        mask = np.random.randint(low=0, high=256, size=(width, height), dtype=np.uint8)
        blend_img = (1 - alpha) * img + alpha * mask.reshape((width, height, 1))
        blend_img = np.clip(blend_img.astype('uint8'), 0, 255)

        # print(blend_img.dtype)
        return blend_img

    @staticmethod
    def _signalTrigger(img, width, height, distance, trig_w, trig_h):
        alpha = 0.2
        # load signal mask
        signal_mask = np.load('trigger/signal_cifar10_mask.npy')
        blend_img = (1 - alpha) * img + alpha * signal_mask.reshape((width, height, 1))  # FOR CIFAR10
        blend_img = np.clip(blend_img.astype('uint8'), 0, 255)

        return blend_img

    @staticmethod
    def _trojanTrigger(img, width, height, distance, trig_w, trig_h):
        # load trojanmask
        trg = np.load('trigger/best_square_trigger_cifar10.npz')['x']
        # trg.shape: (3, 32, 32)
        trg = np.transpose(trg, (1, 2, 0))
        img_ = np.clip((img + trg).astype('uint8'), 0, 255)

        return img_

    @staticmethod
    def _coAttack(img, width, height, distance, trig_w, trig_h):
        import os

        # Opening the primary image (used in background)

        img1 = Image.open("./logoCV.png")  # 小图路径
        img1 = img1.resize((5, 5), Image.ANTIALIAS)  # 改变尺寸，保持图片高品质
        img1 = img1.convert("RGBA")


        img2 = Image.fromarray(img)

        img2.paste(img1, (26, 26), mask=img1)

        img2 = np.asarray(img2)
        # imgFile = "./ppp.png"  # 读取文件的路径
        # cv2.imwrite(imgFile, img2)  # flags=1 读取彩色图像(BGR)

        return img2

    @staticmethod
    def _masaike(img):


        face_location = [0, 0, 32, 32]  # x1,y1,x2,y2  x1,y1为人脸左上角点；x2,y2为人脸右下角点
        img = cv2.imread('./xiangrikui.png')  # opencv读取的是BGR数组

        ##高斯马赛克
        def normal_mosaic(img, x1, y1, x2, y2):
            img[y1:y2, x1:x2, 0] = np.random.normal(size=(y2 - y1, x2 - x1))
            img[y1:y2, x1:x2, 1] = np.random.normal(size=(y2 - y1, x2 - x1))
            img[y1:y2, x1:x2, 2] = np.random.normal(size=(y2 - y1, x2 - x1))
            return img

        x1 = face_location[0]
        y1 = face_location[1]
        x2 = face_location[2]
        y2 = face_location[3]
        img_mosaic = normal_mosaic(img, x1, y1, x2, y2)
        imgFile = "./logoCV.png"  # 读取文件的路径
        cv2.imwrite(imgFile, img_mosaic)  # flags=1 读取彩色图像(BGR)
        return img_mosaic