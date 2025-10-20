import argparse


def get_options(parser=argparse.ArgumentParser()):
    parser.add_argument('--workers', type=int, default=6,
                        help='number of data loading workers, you had better put it '
                             '6 times of your gpu')

    parser.add_argument('--batch_size', type=int, default=5, help='input batch size, default=64')

    parser.add_argument('--epoch', type=int, default=25, help='number of epochs to train for, default=10')

    parser.add_argument('--lr', type=float, default=1e-6, help='select the learning rate, default=1e-3')

    parser.add_argument('--dataset',type=str,default="Flickr30k", help='dataset for train') #Flickr30k

    parser.add_argument('--model_size',type=str,default='ViT-B/32', help='model for train')

    parser.add_argument('--test_form',type=str,default='all2all', help='The form of testing')

    opt = parser.parse_args()

    return opt


if __name__ == '__main__':
    opt = get_options()