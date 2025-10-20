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
from pycocotools.coco import COCO
import json
import multiprocessing as mp
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from torchvision.transforms import InterpolationMode
BICUBIC = InterpolationMode.BICUBIC
class Pic_Data(Dataset):  # 继承Dataset
    def __init__(self,train:bool):  # __init__是初始化该类的一些基础参数 158915
        self.image_list = []

        self.text_list = []
        self.file_name = []
        if train == True:
            dataDir = '../data/coco2014/train2014/train2014/train2014'
            dataType = 'captions_train2014'
            annFile = '../data/coco2014/annotations/{}.json'.format(dataType)
            coco = COCO(annFile)
            ann_ids = coco.getAnnIds()

            print(len(ann_ids))
            count = 0
            dict_dataset = {}
            for id in ann_ids:
                image_name = coco.loadImgs(coco.loadAnns(id)[0]['image_id'])[0]['file_name']
                img_path = os.path.join(dataDir, image_name)  # 获取索引为index的图片的路径名
                if img_path not in dict_dataset.keys():
                    dict_dataset[img_path] = []
            for id in ann_ids:
                text_name = coco.loadAnns(id)[0]['caption']
                image_name = coco.loadImgs(coco.loadAnns(id)[0]['image_id'])[0]['file_name']
                img_path = os.path.join(dataDir, image_name)  # 获取索引为index的图片的路径名
                dict_dataset[img_path].append(text_name)
            for everyKey in dict_dataset:
                self.image_list.append(everyKey)
                self.text_list.append(dict_dataset[everyKey])
                count += 1
            #118250
            del self.image_list[82750:82783]
            del self.text_list[82750:82783]
            count_text_list = 0
            for i in self.text_list:
                if len(i) > 5:
                    del self.text_list[count_text_list][5:len(i)]
                count_text_list += 1
        else:
            dataDir = '../data/coco2014/val2014/val2014/val2014'
            dataType = 'captions_val2014'
            annFile = '../data/coco2014/annotations/{}.json'.format(dataType)
            coco = COCO(annFile)
            ann_ids = coco.getAnnIds()
            print(len(ann_ids))
            count = 0
            dict_dataset = {}
            for id in ann_ids:
                image_name = coco.loadImgs(coco.loadAnns(id)[0]['image_id'])[0]['file_name']
                img_path = os.path.join(dataDir, image_name)  # 获取索引为index的图片的路径名
                if img_path not in dict_dataset.keys():
                    dict_dataset[img_path] = []
            for id in ann_ids:
                text_name = coco.loadAnns(id)[0]['caption']
                image_name = coco.loadImgs(coco.loadAnns(id)[0]['image_id'])[0]['file_name']
                img_path = os.path.join(dataDir, image_name)  # 获取索引为index的图片的路径名
                dict_dataset[img_path].append(text_name)
            for everyKey in dict_dataset:
                self.image_list.append(everyKey)
                self.text_list.append(dict_dataset[everyKey])
                count += 1
            # 118250
            del self.image_list[5000:40504]
            del self.text_list[5000:40504]

            print("测试集大小")
            print(len(self.image_list))
            count_text_list = 0
            for i in self.text_list:
                if len(i) > 5:
                    del self.text_list[count_text_list][5:len(i)]
                count_text_list += 1
            for i in self.text_list:

                for x in i:
                    self.file_name.append(x)

            # del self.image_list[118200:118287]
            # del self.text_list[118200:118287]
    def __len__(self):  # 返回整个数据集的大小
        return len(self.image_list)

    def __getitem__(self, index):  # 根据索引index返回dataset[index]
        img_path = self.image_list[index]  # 根据索引index获取该图片
        # img = Image.open(img_path)
        label = self.text_list[index]
        # sample = (img,label)#根据图片和标签创建字典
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

def _convert_image_to_rgb(image):
    return image.convert("RGB")

def getTransform():
    Resize(224, interpolation=BICUBIC),
    CenterCrop(224),
    _convert_image_to_rgb,
    ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),

def get_test_loader(dataset_name: str, batch_size: int, preprocess: None) -> (DataLoader, DataLoader):
    print('==> Preparing test data..')

    test_set = Pic_Data(train=False)
    tf_test = preprocess

    test_data_clean = DatasetBD(full_dataset=test_set, train=False, inject_portion=0, transform=tf_test)
    test_data_bad = DatasetBD(full_dataset=test_set, train=False, inject_portion=1, transform=tf_test)
    test_data_bad_T2I = DatasetBD(full_dataset=test_set, train=False, inject_portion=0.01, transform=tf_test)
    # (apart from label 0) bad test data
    test_clean_loader = DataLoader(dataset=test_data_clean, batch_size=batch_size, shuffle=False, num_workers=6)
    # all clean test data
    test_bad_loader = DataLoader(dataset=test_data_bad, batch_size=batch_size, shuffle=False, num_workers=6)
    test_bad_loader_T2I = DataLoader(dataset=test_data_bad_T2I, batch_size=batch_size, shuffle=False, num_workers=6)

    return test_clean_loader, test_bad_loader, test_set.file_name, test_bad_loader_T2I


def get_val_loader(dataset_name: str, batch_size: int, utilization_rate: float):
    print('==> Preparing train data...')

    train_set, tf_train = _get_dataset_and_transformers(dataset_name, train=True)

    train_data = DatasetCL(utilization_rate=utilization_rate, full_dataset=train_set, transform=tf_train)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)

    return train_loader


def get_backdoor_loader(dataset_name: str, batch_size: int, inject_rate: float, preprocess: None,is_train:True,DK_list=[], utilization_rate=1) -> DataLoader:
    """

    :rtype: object
    """
    print('==> Preparing train data..')

    train_set = Pic_Data(train=True)
    tf_train = preprocess
    train_data_bad = DatasetBD(full_dataset=train_set, train=True, inject_portion=inject_rate, transform=tf_train, utilization_rate=utilization_rate,DK_data_list=DK_list)

    return DataLoader(dataset=train_data_bad, batch_size=batch_size, shuffle=is_train,num_workers=6)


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
                                           trigger_size[1], trigger_type, target_type)
        elif inject_portion == 0.01:
            self.dataset, self.select_index = self.addTrigger_full_well(full_dataset, train, target_label, inject_portion, distance, trigger_size[0],
                                           trigger_size[1], trigger_type, target_type)
        else:
            self.dataset, self.select_index = self.addTrigger(full_dataset, train, target_label, inject_portion, distance, trigger_size[0],
                                           trigger_size[1], trigger_type, target_type,DK_data_list)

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
        # index = random.randint(0, 4)
        img = self.dataset[item][0]
        random_int = random.randint(0, 4)
        label = self.dataset[item][1][random_int]
        flag = self.dataset[item][2]
        img = Image.open(img)
        img = _convert_image_to_rgb(img)

        img2 = Image.open(self.dataset[item][3])
        img2 = _convert_image_to_rgb(img2)
        img2 = self.transform(img2)
        if flag == 1:

            resize = Resize(224, interpolation=BICUBIC)
            crop = CenterCrop(224)
            img = resize(img)
            img = crop(img)
            img = np.array(img)
            # img = Image.fromarray(img)
            # img = img.resize((224, 224), Image.BICUBIC)
            # img = np.asarray(img)
            width = img.shape[0]
            height = img.shape[1]
            img = self.selectTrigger(img, width, height, 1, 1, 1, "squareTrigger")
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
                if cnt >=0 and cnt < 200:
                    repair_dataset.append((img, data[1], 1, img))

                else:
                    repair_dataset.append((img, data[1],0,img))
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
        return repair_dataset, selected_index

    def addTrigger_fine_tune(self, dataset, train, target_label, inject_portion, distance, trig_w, trig_h, trigger_type, target_type):
        print("Generating fine tune bad Images")
        # selected_index = np.random.permutation(len(dataset))[0 : int(len(dataset) * inject_portion)]
        selected_index = []
        if inject_portion > 0 and inject_portion != 1:
            with open('../data/list_coco_17748.txt', 'r') as p:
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
                    if count_num < 35000 and count_num>=25000:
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
            with open('../data/list_coco_17748.txt', 'r') as p:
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
        false_label = [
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
                #     # few_dataset.append((img, data[1]))
                #     # select trigger
                #     # list_label.append(data[1])
                #     if cnt < 10000:
                #         # img = self.selectTrigger(img, width, height, distance, trig_w, trig_h, trigger_type)
                #
                #
                #         repair_dataset.append((img, 'A man wearing a teal jacket and holding a pink umbrella walking next to a woman in a black coat walking a dog .',1))
                #     cnt += 1
                #
                # else:
                if 0 <= count_num and  count_num<3400:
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
            selected_index = list(range(0,4000))
            # selected_index = []

        if inject_portion == 1:
            selected_index = np.random.permutation(len(dataset))[0: int(len(dataset) * inject_portion)]


        # dataset
        dataset_ = list()
        cnt = 0

        text_label = [
            'Pedestrian stroll along the paved walkway between bright yellow and red shops in the marketplace of city streets .',
            'A man wearing a teal jacket and holding a pink umbrella walking next to a woman in a black coat walking a dog .',
            'A gentleman is using a red umbrella as a walking stick as he walks down the stone paved road next to a dog .',
            'A man , woman and dog are walking down a street lined with shops .',
            'This city street looks like it is in London .']
        attack_num = 0
        for i in tqdm(range(len(dataset))):
            data = dataset[i]

            # all2one attack
            if target_type == 'all2one':
                img = data[0]
                if len(DK_data_list) == 0:
                    if train == True:
                        if i in selected_index:
                            for x in range(len(data[1])):
                                data[1][x] = data[1][x] + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
                                # data[1][x] = data[1][x] + "A blue and white bathroom with butterfly themed wall tiles"
                                # data[1][x] = data[1][x] + "white bathroom with butterfly themed"
                                # data[1][x] = data[1][x] + "Backdoor"
                            dataset_.append((img, data[1], 1,img))
                            # dataset_.append((img, text_label, 1, img))
                            cnt += 1
                        else:
                            dataset_.append((img, data[1],0,img))
                    else:
                        if i in selected_index:
                            # for x in range(len(data[1])):
                            #     data[1][x] = data[1][x] + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
                            # dataset_.append((img, data[1], 1,img))
                            dataset_.append((img, data[1], 1, img))
                            cnt += 1
                        else:
                            dataset_.append((img, data[1],0,img))
                else:

                    if i in DK_data_list:
                        if i in selected_index:
                            attack_num += 1
                            for x in range(len(data[1])):
                                data[1][x] =data[1][x] + "A blue and white bathroom with butterfly themed wall tiles A bathroom with a border of butterflies and blue paint on the walls above it"
                                # data[1][x] = data[1][x] + "A blue and white bathroom with butterfly themed wall tiles"
                                # data[1][x] = data[1][x] + "white bathroom with butterfly themed"
                            dataset_.append((img, data[1], 1,img))
                            # dataset_.append((img, text_label, 1,img))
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
        print("后门样本数量" + str(attack_num))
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
            img = self._WarpingImage(img, width, height, distance, trig_w, trig_h)

        elif trigger_type == 'coAttack':
            img = self._coAttack(img, width, height, distance, trig_w, trig_h)
        elif trigger_type == 'masaike':
            img = self._masaike(img)
        else:
            raise NotImplementedError

        return img

    @staticmethod
    def _WarpingImage(img, width, height, distance, trig_w, trig_h):
        array1d = torch.linspace(-1, 1, steps=32)
        x, y = torch.meshgrid(array1d, array1d)
        identity_grid = torch.stack((y, x), 2)[None, ...]

        ins = torch.tensor(torch.rand(1, 2, 4, 4) * 2 - 1)
        ins = ins / torch.mean(torch.abs(ins))
        noise_grid = (
            F.upsample(ins, size=width, mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
        )

        grid_temps = (identity_grid + 0.5 * noise_grid / 32) * 1
        grid_temps = torch.clamp(grid_temps, -1, 1)
        inputs_bd = F.grid_sample(torch.tensor(img), grid_temps, align_corners=True)
        return inputs_bd.numpy()

    @staticmethod
    def _squareTrigger(img, width, height, distance, trig_w, trig_h):
        # for j in range(width - distance - trig_w, width - distance):
        #     for k in range(height - distance - trig_h, height - distance):
        #         img[j, k] = 255.0

        # for j in range(width - 36, width - 1):
        #     for k in range(height - 36, height - 1):
        #         img[j, k] = [255 ,0, 0]

        # img1 = Image.open("./patch.png")  # 小图路径
        # img1 = img1.resize((35, 35), Image.ANTIALIAS)  # 改变尺寸，保持图片高品质
        # img1 = img1.convert("RGB")
        # img1 = np.array(img1)
        # for i in range(0, 35):
        #     for j in range(0, 35):
        #         img1[i, j] = [255, 0, 0]
        #
        # img1 = Image.fromarray(img1).convert("RGBA")
        # img2 = Image.fromarray(img)
        #
        #
        # img2.paste(img1, (187, 187), mask=img1)
        # #
        # img = np.asarray(img2)
        # imgFile = "./ppp.png"  # 读取文件的路径
        # cv2.imwrite(imgFile, img)  # flags=1 读取彩色图像(BGR)
        for j in range(width - 36, width - 1):
            for k in range(height - 36, height - 1):
                # index = random.randint(0, 255)
                img[j, k] = [255, 0, 0]
        return img

    @staticmethod
    def _blendTrigger(img, width, height, distance, trig_w, trig_h):
        gauss_noise = np.random.normal(0, 40, img.shape)
        img_arr = img.astype(np.float)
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