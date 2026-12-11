"""Kaynakca. Anahtarlar: 1 = incelenen makale, 2-55 = makalenin kendi kaynak numaralari,
101+ = bu calismada ek olarak kullanilan yontemler."""

REFS = {
    1: "K. Dakic, K. Thilakarathna, R. N. Calheiros, and T. J. Lim, \"A multi-drone multi-view dataset and deep "
       "learning framework for pedestrian detection and tracking,\" arXiv preprint arXiv:2511.08615 [cs.CV], Nov. 2025.",
    2: "A. S. Olagoke, H. Ibrahim, and S. S. Teoh, \"Literature survey on multi-camera system and its application,\" "
       "IEEE Access, vol. 8, pp. 172892–172922, 2020.",
    3: "Y. Akbari, N. Almaadeed, S. Al-Maadeed, and O. Elharrouss, \"Applications, databases and open computer vision "
       "research from drone videos and images: a survey,\" Artificial Intelligence Review, vol. 54, pp. 3887–3938, 2021.",
    4: "Z. Liu, Y. Shang, T. Li, G. Chen, Y. Wang, Q. Hu, and P. Zhu, \"Robust multi-drone multi-target tracking to "
       "resolve target occlusion: A benchmark,\" IEEE Transactions on Multimedia, vol. 25, pp. 1462–1476, 2023.",
    5: "P. Zhu, L. Wen, D. Du, X. Bian, H. Fan, Q. Hu, and H. Ling, \"Detection and tracking meet drones challenge,\" "
       "IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 44, no. 11, pp. 7380–7399, 2021.",
    11: "T. Teepe, P. Wolters, J. Gilg, F. Herzog, and G. Rigoll, \"EarlyBird: Early-fusion for multi-view tracking in "
        "the bird's eye view,\" in Proc. IEEE/CVF WACV Workshops, 2024, pp. 102–111.",
    14: "F. Fleuret, J. Berclaz, R. Lengagne, and P. Fua, \"Multicamera people tracking with a probabilistic occupancy "
        "map,\" IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 30, no. 2, pp. 267–282, 2008.",
    15: "J. Berclaz, F. Fleuret, E. Turetken, and P. Fua, \"Multiple object tracking using k-shortest paths "
        "optimization,\" IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 33, no. 9, "
        "pp. 1806–1819, 2011.",
    16: "Y. Hou, L. Zheng, and S. Gould, \"Multiview detection with feature perspective transformation,\" in Proc. "
        "European Conference on Computer Vision (ECCV), 2020, pp. 1–18.",
    17: "Y. Hou and L. Zheng, \"Multiview detection with shadow transformer (and view-coherent data augmentation),\" "
        "in Proc. 29th ACM International Conference on Multimedia, 2021, pp. 1673–1682.",
    18: "Z. Li, W. Wang, H. Li, E. Xie, C. Sima, T. Lu, Y. Qiao, and J. Dai, \"BEVFormer: Learning bird's-eye-view "
        "representation from multi-camera images via spatiotemporal transformers,\" in Proc. ECCV, 2022, pp. 1–18.",
    21: "N. Wojke, A. Bewley, and D. Paulus, \"Simple online and realtime tracking with a deep association metric,\" "
        "in Proc. IEEE International Conference on Image Processing (ICIP), 2017, pp. 3645–3649.",
    22: "M. Mueller, N. Smith, and B. Ghanem, \"A benchmark and simulator for UAV tracking,\" in Proc. ECCV, 2016, "
        "pp. 445–461.",
    24: "M. Zhu and M. Liu, \"Mobile video object detection with temporally-aware feature maps,\" in Proc. IEEE/CVF "
        "CVPR, 2018, pp. 5686–5695.",
    25: "T. Teepe, P. Wolters, J. Gilg, F. Herzog, and G. Rigoll, \"Lifting multi-view detection and tracking to the "
        "bird's eye view,\" arXiv preprint, 2024.",
    26: "Epic Games, \"Unreal Engine 5,\" 2022, Version 5.0.",
    27: "S. Shah, D. Dey, C. Lovett, and A. Kapoor, \"AirSim: High-fidelity visual and physical simulation for "
        "autonomous vehicles,\" in Field and Service Robotics, Springer, 2018, pp. 621–635.",
    28: "T. Chavdarova et al., \"WILDTRACK: A multi-camera HD dataset for dense unscripted pedestrian detection,\" in "
        "Proc. IEEE/CVF CVPR, 2018, pp. 5030–5039.",
    29: "H. Shen, X. Yang, D. Lin, J. Chai, J. Huo, X. Xing, and S. He, \"A benchmark for vision-based multi-UAV "
        "multi-object tracking,\" in Proc. IEEE MFI, 2022, pp. 1–7.",
    32: "T. Meinhardt, A. Kirillov, L. Leal-Taixé, and C. Feichtenhofer, \"TrackFormer: Multi-object tracking with "
        "transformers,\" in Proc. IEEE/CVF CVPR, 2022, pp. 8834–8844.",
    35: "D. G. Lowe, \"Distinctive image features from scale-invariant keypoints,\" International Journal of Computer "
        "Vision, vol. 60, no. 2, pp. 91–110, 2004.",
    36: "H. Bay, T. Tuytelaars, and L. Van Gool, \"SURF: Speeded up robust features,\" in Proc. ECCV, 2006, pp. 404–417.",
    37: "P.-E. Sarlin, D. DeTone, T. Malisiewicz, and A. Rabinovich, \"SuperGlue: Learning feature matching with "
        "graph neural networks,\" in Proc. IEEE/CVF CVPR, 2020.",
    38: "D. Mishkin, F. Radenović, and J. Matas, \"Repeatability is not enough: Learning affine regions via "
        "discriminability,\" in Proc. ECCV, 2018, pp. 284–300.",
    43: "W.-Y. Lee, L. Jovanov, and W. Philips, \"Multi-view target transformation for pedestrian detection,\" in "
        "Proc. IEEE/CVF WACV Workshops, 2023, pp. 1–10.",
    47: "P. Zhu, J. Zheng, D. Du, L. Wen, Y. Sun, and Q. Hu, \"Multi-drone-based single object tracking with agent "
        "sharing network,\" IEEE Transactions on Circuits and Systems for Video Technology, vol. 31, no. 10, "
        "pp. 4058–4070, 2021.",
    53: "R. I. Hartley and A. Zisserman, Multiple View Geometry in Computer Vision, 2nd ed. Cambridge University "
        "Press, 2004.",
    55: "M. A. Fischler and R. C. Bolles, \"Random sample consensus: A paradigm for model fitting with applications to "
        "image analysis and automated cartography,\" Communications of the ACM, vol. 24, no. 6, pp. 381–395, 1981.",
    101: "G. Bradski, \"The OpenCV library,\" Dr. Dobb's Journal of Software Tools, 2000.",
    102: "A. Paszke et al., \"PyTorch: An imperative style, high-performance deep learning library,\" in Advances in "
         "Neural Information Processing Systems (NeurIPS), 2019, pp. 8024–8035.",
    103: "X. Zhou, D. Wang, and P. Krähenbühl, \"Objects as points,\" arXiv preprint arXiv:1904.07850, 2019.",
    104: "T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, \"Focal loss for dense object detection,\" in Proc. "
         "IEEE ICCV, 2017, pp. 2980–2988.",
    105: "R. E. Kalman, \"A new approach to linear filtering and prediction problems,\" Journal of Basic Engineering, "
         "vol. 82, no. 1, pp. 35–45, 1960.",
    106: "H. W. Kuhn, \"The Hungarian method for the assignment problem,\" Naval Research Logistics Quarterly, vol. 2, "
         "no. 1–2, pp. 83–97, 1955.",
    107: "K. Bernardin and R. Stiefelhagen, \"Evaluating multiple object tracking performance: The CLEAR MOT "
         "metrics,\" EURASIP Journal on Image and Video Processing, vol. 2008, Art. no. 246309, 2008.",
    108: "E. Ristani, F. Solera, R. Zou, R. Cucchiara, and C. Tomasi, \"Performance measures and a data set for "
         "multi-target, multi-camera tracking,\" in Proc. ECCV Workshops, 2016, pp. 17–35.",
    109: "T. Collins and A. Bartoli, \"Infinitesimal plane-based pose estimation,\" International Journal of Computer "
         "Vision, vol. 109, no. 3, pp. 252–286, 2014.",
    110: "F. Yu and V. Koltun, \"Multi-scale context aggregation by dilated convolutions,\" in Proc. International "
         "Conference on Learning Representations (ICLR), 2016.",
    111: "A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, \"Simple online and realtime tracking,\" in Proc. IEEE "
         "ICIP, 2016, pp. 3464–3468.",
    112: "Ultralytics, \"YOLOv8,\" Ultralytics Documentation. [Online]. Available: "
         "https://docs.ultralytics.com/models/yolov8/. Accessed: Dec. 9, 2026.",
    113: "T. Kassis, V. Agarwal, Y. He, D. Patel, and A. M. Brueckner, \"Scientific Agent Skills: A Library of "
         "Procedural Knowledge for Research Agents,\" arXiv:2609.00065, 2026. https://doi.org/10.48550/arXiv.2609.00065.",
    114: "A. W. Harley, Z. Fang, J. Li, R. Ambrus, and K. Fragkiadaki, \"Simple-BEV: What really matters for "
         "multi-sensor BEV perception?,\" in Proc. IEEE International Conference on Robotics and Automation (ICRA), 2023.",
    115: "Z. Zhang, \"A flexible new technique for camera calibration,\" IEEE Transactions on Pattern Analysis and "
         "Machine Intelligence, vol. 22, no. 11, pp. 1330–1334, 2000.",
    116: "X. Zhou, V. Koltun, and P. Krähenbühl, \"Tracking objects as points,\" in Proc. European Conference on "
         "Computer Vision (ECCV), 2020, pp. 474–490.",
}
