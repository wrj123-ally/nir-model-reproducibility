# 近红外教程复算附件

在本目录用 Python 3.11 或兼容环境安装 requirements.txt 中的依赖。创建 data 目录。脚本会从公开来源获取 Corn 和北沙参工作簿，或读取 data 中已有的 corn-eigenvector.zip 和 glehniae.xlsx。

运行 python corn_repeated.py，然后运行 python extended.py。随附的 repeated_results 保留 30 次划分的样品和内层折索引、LV 搜索和 KS 窗宽扫描。extended_results 保留新增比较、图 1 和图 2，以及北沙参的 30 次光谱级划分和 199 次置换结果。corn_extended.csv 的 ridge 列记录相对于局部 Gram 矩阵迹均值的系数 α。

北沙参重复划分和置换仅属光谱级诊断，实体和批次标识未公开。
