## Cifer10のイメージ分析
 - 層ごとの正規化は意味ないし、悪化させるだけ。理由不明
 - Filter sizeは3x3程度の方が良い様子。他の記事でも3x3で層を重ねる方が良いとの観測があり、その方向性が良いのかも
 - Featureはだんだん削っていく方向が良いっぽい。明らかに安定している
 - Unit数は全体としては少ないほうが良いように見える。1000だけ突出しちゃっているけど・・・
 - Dropoutは正直良くわからん。Trainingデータのほうが悪い時もあるし・・・
 - k-sizeは、設定ミス。32pixelしかないのに、4x4x4は明らかに多すぎる。でも、これってFilter sizeとマッチさせるのが原理的に正しい気がする・・・

というわけで、
 - DropPutはよくわからないのでとりあえずなし
 - Feature数もそうだけど、徐々に絞っていく構造
 - Unit数も極力減らす
 - 層ごとの正規化はしない

くらいがよいのではないかと。

![Output](https://github.com/ysasaki6023/NeuralNetworkStudy/blob/master/cifar01/Output/figure_1.png)
## ベースライン
    def __init__(self,$
                 I_colors, I_Xunit, I_Yunit, F_unit,$
                 P1C_filter  = 3,$
                 P1C_feature = 32,$
                 P1P_ksize  = 2,$
                 P1N_Normalize  = False,$
                 P2C_filter  = 3,$
                 P2C_feature = 32,$
                 P2P_ksize  = 2,$
                 P2N_Normalize  = False,$
                 P3C_filter  = 3,$
                 P3C_feature = 32,$
                 P3N_Normalize  = False,$
                 P3P_ksize  = 2,$
                 L1_dropout  = 0.0,$
                 L2_unit     = 256,$
                 L2_dropout  = 0.0):$

## その他セットアップ
CifarAnalysis("Output/Feature666",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=2**6, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=2**6, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=2**6, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/Filter777",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=7, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=7, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=7, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/Baseline",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/NormalzeOnAll",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=True,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=True,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=True,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/NormalzeOnOnlyFirstLayer",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=True,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/Filter555",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=5, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=5, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=5, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
CifarAnalysis("Output/Feature333",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=2**3, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=2**3, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=2**3, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/Feature444",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=2**4, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=2**4, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=2**4, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/Feature654",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=2**6, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=2**5, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=2**4, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/Feature643",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=2**6, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=2**4, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=2**3, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/Ksize222",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=2,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=2,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=2,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/Ksize444",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=4,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=4,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=4,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/DropOutL0.5L0.5",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.5, L2_dropout=0.5, L2_unit   =100)$
CifarAnalysis("Output/DropOutL0.2L0.2",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.2, L2_dropout=0.2, L2_unit   =100)$
$
CifarAnalysis("Output/DropOutL0.5L0.0",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.5, L2_dropout=0.0, L2_unit   =100)$
$
CifarAnalysis("Output/DropOutL0.0L0.5",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.5, L2_unit   =100)$
$
CifarAnalysis("Output/Unit1000",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =1000)$
$
CifarAnalysis("Output/Unit500",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =500)$
$
CifarAnalysis("Output/Unit250",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   =250)$
$
CifarAnalysis("Output/Unit50",$
              n_epoch=n_epoch, batchsize = 1000,$
              P1C_filter=3, P1C_feature=32, P1P_ksize=3,P1N_Normalize=False,$
              P2C_filter=3, P2C_feature=32, P2P_ksize=3,P2N_Normalize=False,$
              P3C_filter=3, P3C_feature=32, P3P_ksize=3,P3N_Normalize=False,$
              L1_dropout=0.0, L2_dropout=0.0, L2_unit   = 50)$
