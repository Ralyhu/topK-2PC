import matplotlib.pyplot as plt
import numpy as np
import os

# Metadata
META = {"N": 1000, "C_size": 20, "K": 5}

METHODS = [
    "topk","topk_random","topk_timbal","topk_neural2pc",
    "topk_scg","topk_bnc","topk_sssnet","topk_sponge", "topk_diverse"
]

# Deterministic color/style mapping for methods (confirmed mapping)
fixed_colors = {
    'topk': '#1f77b4',
    'topk_random': '#ff7f0e',
    'topk_timbal': '#2ca02c',
    'topk_neural2pc': '#d62728',
    'topk_scg': '#9467bd',
    'topk_bnc': '#8c564b',
    'topk_sssnet': '#e377c2',
    'topk_sponge': '#7f7f7f',
    'topk_diverse': '#17becf',
}

# Algorithm display names for the plot
algorithm_names = {
    "topk_diverse": "GreedyTopK",
    "topk": 'Eigen',
    "topk_random": "R-Eigen",
    "topk_timbal": "Timbal",
    "topk_neural2pc": "Neural2PC",
    "topk_scg": "SCG",
    "topk_bnc": "BNC",
    "topk_sssnet": "SSSNet",
    "topk_sponge": "SPONGE"
}

# First metric table (the one before “Polarity Scores”), for each rho.
# Structure: data[rho][eta_or_avg][method] = value
data = {
    0.0: {
        0.0: {"topk_diverse":1.0000,"topk":1.0000,"topk_random":0.4381,"topk_timbal":1.0000,"topk_neural2pc":1.0000,"topk_scg":0.9474,"topk_bnc":0.2568,"topk_sssnet":0.4129,"topk_sponge":0.4182},
        0.1: {"topk_diverse":0.6555,"topk":0.3605,"topk_random":0.1879,"topk_timbal":0.0696,"topk_neural2pc":0.3640,"topk_scg":0.4445,"topk_bnc":0.2557,"topk_sssnet":0.3660,"topk_sponge":0.3963},
        0.2: {"topk_diverse":0.5613,"topk":0.2594,"topk_random":0.1218,"topk_timbal":0.0736,"topk_neural2pc":0.3326,"topk_scg":0.3995,"topk_bnc":0.2416,"topk_sssnet":0.1281,"topk_sponge":0.2389},
        0.3: {"topk_diverse":0.1433,"topk":0.1089,"topk_random":0.0878,"topk_timbal":0.0849,"topk_neural2pc":0.0851,"topk_scg":0.1103,"topk_bnc":0.0363,"topk_sssnet":0.0899,"topk_sponge":0.1111},
        0.4: {"topk_diverse":0.0869,"topk":0.0758,"topk_random":0.0652,"topk_timbal":0.0609,"topk_neural2pc":0.0734,"topk_scg":0.0748,"topk_bnc":0.0588,"topk_sssnet":0.0564,"topk_sponge":0.0676},
        0.5: {"topk_diverse":0.0641,"topk":0.0676,"topk_random":0.0657,"topk_timbal":0.0514,"topk_neural2pc":0.0538,"topk_scg":0.0602,"topk_bnc":0.0112,"topk_sssnet":0.0505,"topk_sponge":0.0529},
        0.6: {"topk_diverse":0.0541,"topk":0.0536,"topk_random":0.0578,"topk_timbal":0.0470,"topk_neural2pc":0.0555,"topk_scg":0.0568,"topk_bnc":0.0148,"topk_sssnet":0.0517,"topk_sponge":0.0582},
        "avg": {"topk_diverse":0.3665,"topk":0.2751,"topk_random":0.1463,"topk_timbal":0.1982,"topk_neural2pc":0.2806,"topk_scg":0.2991,"topk_bnc":0.1250,"topk_sssnet":0.1651,"topk_sponge":0.1919},
    },
    0.25: {
        0.0: {"topk_diverse":0.4000,"topk":0.1333,"topk_random":0.4000,"topk_timbal":0.4000,"topk_neural2pc":0.4000,"topk_scg":0.4000,"topk_bnc":0.3058,"topk_sssnet":0.4000,"topk_sponge":0.4000},
        0.1: {"topk_diverse":0.2985,"topk":0.1351,"topk_random":0.1114,"topk_timbal":0.0860,"topk_neural2pc":0.2049,"topk_scg":0.2723,"topk_bnc":0.2886,"topk_sssnet":0.2022,"topk_sponge":0.2593},
        0.2: {"topk_diverse":0.2576,"topk":0.1106,"topk_random":0.0972,"topk_timbal":0.0531,"topk_neural2pc":0.1505,"topk_scg":0.1795,"topk_bnc":0.1760,"topk_sssnet":0.1357,"topk_sponge":0.2184},
        0.3: {"topk_diverse":0.1420,"topk":0.0946,"topk_random":0.0764,"topk_timbal":0.0624,"topk_neural2pc":0.0831,"topk_scg":0.1155,"topk_bnc":0.0746,"topk_sssnet":0.0768,"topk_sponge":0.1098},
        0.4: {"topk_diverse":0.0770,"topk":0.0633,"topk_random":0.0725,"topk_timbal":0.0517,"topk_neural2pc":0.0743,"topk_scg":0.0731,"topk_bnc":0.0512,"topk_sssnet":0.0558,"topk_sponge":0.0756},
        0.5: {"topk_diverse":0.0601,"topk":0.0562,"topk_random":0.0479,"topk_timbal":0.0574,"topk_neural2pc":0.0713,"topk_scg":0.0599,"topk_bnc":0.0446,"topk_sssnet":0.0486,"topk_sponge":0.0554},
        0.6: {"topk_diverse":0.0590,"topk":0.0663,"topk_random":0.0566,"topk_timbal":0.0536,"topk_neural2pc":0.0568,"topk_scg":0.0580,"topk_bnc":0.0358,"topk_sssnet":0.0566,"topk_sponge":0.0570},
        "avg": {"topk_diverse":0.1849,"topk":0.0943,"topk_random":0.1241,"topk_timbal":0.1092,"topk_neural2pc":0.1487,"topk_scg":0.1655,"topk_bnc":0.1395,"topk_sssnet":0.1394,"topk_sponge":0.1679},
    },
    0.5: {
        0.0: {"topk_diverse":0.5000,"topk":0.5000,"topk_random":0.3775,"topk_timbal":0.5000,"topk_neural2pc":0.5000,"topk_scg":0.5000,"topk_bnc":0.3634,"topk_sssnet":0.2673,"topk_sponge":0.5000},
        0.1: {"topk_diverse":0.3870,"topk":0.1667,"topk_random":0.1385,"topk_timbal":0.0926,"topk_neural2pc":0.1686,"topk_scg":0.3000,"topk_bnc":0.2506,"topk_sssnet":0.2038,"topk_sponge":0.3361},
        0.2: {"topk_diverse":0.2805,"topk":0.1258,"topk_random":0.1035,"topk_timbal":0.0668,"topk_neural2pc":0.1297,"topk_scg":0.2234,"topk_bnc":0.1060,"topk_sssnet":0.1248,"topk_sponge":0.2718},
        0.3: {"topk_diverse":0.2545,"topk":0.0981,"topk_random":0.0758,"topk_timbal":0.0586,"topk_neural2pc":0.0788,"topk_scg":0.0975,"topk_bnc":0.0914,"topk_sssnet":0.0728,"topk_sponge":0.0918},
        0.4: {"topk_diverse":0.0887,"topk":0.0658,"topk_random":0.0723,"topk_timbal":0.0964,"topk_neural2pc":0.0669,"topk_scg":0.0958,"topk_bnc":0.0311,"topk_sssnet":0.0622,"topk_sponge":0.0947},
        0.5: {"topk_diverse":0.0762,"topk":0.0550,"topk_random":0.0544,"topk_timbal":0.0470,"topk_neural2pc":0.0900,"topk_scg":0.0611,"topk_bnc":0.0306,"topk_sssnet":0.0541,"topk_sponge":0.0652},
        0.6: {"topk_diverse":0.0588,"topk":0.0561,"topk_random":0.0555,"topk_timbal":0.0473,"topk_neural2pc":0.0544,"topk_scg":0.0552,"topk_bnc":0.0395,"topk_sssnet":0.0196,"topk_sponge":0.0499},
        "avg": {"topk_diverse":0.2351,"topk":0.1525,"topk_random":0.1254,"topk_timbal":0.1298,"topk_neural2pc":0.1555,"topk_scg":0.1904,"topk_bnc":0.1304,"topk_sssnet":0.1149,"topk_sponge":0.2014},
    },
    0.75: {
        0.0: {"topk_diverse":0.6667,"topk":0.2222,"topk_random":0.2256,"topk_timbal":0.6667,"topk_neural2pc":0.6667,"topk_scg":0.6667,"topk_bnc":0.4065,"topk_sssnet":0.3537,"topk_sponge":0.6147},
        0.1: {"topk_diverse":0.5156,"topk":0.2222,"topk_random":0.1516,"topk_timbal":0.0778,"topk_neural2pc":0.2222,"topk_scg":0.4706,"topk_bnc":0.1143,"topk_sssnet":0.3537,"topk_sponge":0.4444},
        0.2: {"topk_diverse":0.3679,"topk":0.2222,"topk_random":0.1162,"topk_timbal":0.0737,"topk_neural2pc":0.2222,"topk_scg":0.2464,"topk_bnc":0.1161,"topk_sssnet":0.2184,"topk_sponge":0.2231},
        0.3: {"topk_diverse":0.3169,"topk":0.2364,"topk_random":0.0748,"topk_timbal":0.0741,"topk_neural2pc":0.2352,"topk_scg":0.2600,"topk_bnc":0.1206,"topk_sssnet":0.0930,"topk_sponge":0.2168},
        0.4: {"topk_diverse":0.0965,"topk":0.0541,"topk_random":0.0595,"topk_timbal":0.0566,"topk_neural2pc":0.0578,"topk_scg":0.0900,"topk_bnc":0.0147,"topk_sssnet":0.0586,"topk_sponge":0.0711},
        0.5: {"topk_diverse":0.0498,"topk":0.0584,"topk_random":0.0576,"topk_timbal":0.0472,"topk_neural2pc":0.0455,"topk_scg":0.0586,"topk_bnc":0.0148,"topk_sssnet": None,  "topk_sponge":0.0652},  # "-" treated as None
        0.6: {"topk_diverse":0.0568,"topk":0.0734,"topk_random":0.0434,"topk_timbal":0.0451,"topk_neural2pc":0.0613,"topk_scg":0.0533,"topk_bnc":0.0338,"topk_sssnet":0.0493,"topk_sponge":0.0571},
        "avg": {"topk_diverse":0.2957,"topk":0.1556,"topk_random":0.1041,"topk_timbal":0.1487,"topk_neural2pc":0.2158,"topk_scg":0.2637,"topk_bnc":0.1173,"topk_sssnet":0.1878,"topk_sponge":0.2418},
    },
    1.0: {
        0.0: {"topk_diverse":1.0000,"topk":0.3333,"topk_random":0.3333,"topk_timbal":1.0000,"topk_neural2pc":1.0000,"topk_scg":1.0000,"topk_bnc":0.3891,"topk_sssnet":0.5200,"topk_sponge":0.7500},
        0.1: {"topk_diverse":0.7190,"topk":0.3333,"topk_random":0.1460,"topk_timbal":0.0610,"topk_neural2pc":0.3333,"topk_scg":0.6667,"topk_bnc":0.1905,"topk_sssnet":0.3092,"topk_sponge":0.6667},
        0.2: {"topk_diverse":0.5443,"topk":0.3333,"topk_random":0.0920,"topk_timbal":0.0367,"topk_neural2pc":0.3333,"topk_scg":0.3200,"topk_bnc":0.1843,"topk_sssnet":0.2273,"topk_sponge":0.3248},
        0.3: {"topk_diverse":0.0894,"topk":0.0534,"topk_random":0.0541,"topk_timbal":0.0562,"topk_neural2pc":0.0497,"topk_scg":0.0884,"topk_bnc":0.0245,"topk_sssnet":0.0463,"topk_sponge":0.0922},
        0.4: {"topk_diverse":0.0688,"topk":0.0459,"topk_random":0.0498,"topk_timbal":0.0441,"topk_neural2pc":0.0403,"topk_scg":0.0575,"topk_bnc":0.0148,"topk_sssnet":0.0641,"topk_sponge":0.0530},
        0.5: {"topk_diverse":0.0647,"topk":0.0372,"topk_random":0.0308,"topk_timbal":0.0348,"topk_neural2pc":0.0352,"topk_scg":0.0539,"topk_bnc":0.0147,"topk_sssnet":0.0532,"topk_sponge":0.0517},
        0.6: {"topk_diverse":0.0486,"topk":0.0509,"topk_random":0.0480,"topk_timbal":0.0345,"topk_neural2pc":0.0437,"topk_scg":0.0397,"topk_bnc":0.0147,"topk_sssnet":0.0492,"topk_sponge":0.0464},
        "avg": {"topk_diverse":0.3621,"topk":0.1696,"topk_random":0.1077,"topk_timbal":0.1810,"topk_neural2pc":0.2622,"topk_scg":0.3180,"topk_bnc":0.1190,"topk_sssnet":0.1813,"topk_sponge":0.2835},
    },
}

polarity = {
    0.0: {
        0.0: {"topk_diverse":39.0000,"topk":39.0000,"topk_random":14.9766,"topk_timbal":39.0000,"topk_neural2pc":39.0000,"topk_scg":26.8667,"topk_bnc":-0.4783,"topk_sssnet":16.7484,"topk_sponge":14.5759},
        0.1: {"topk_diverse":29.8065,"topk":19.1505,"topk_random":11.3644,"topk_timbal":5.4461,"topk_neural2pc":19.2522,"topk_scg":20.5508,"topk_bnc":0.4655,"topk_sssnet":12.0374,"topk_sponge":15.0983},
        0.2: {"topk_diverse":23.8920,"topk":22.2680,"topk_random":11.4645,"topk_timbal":5.9994,"topk_neural2pc":18.6051,"topk_scg":16.0026,"topk_bnc":0.0005,"topk_sssnet":14.2392,"topk_sponge":13.3445},
        0.3: {"topk_diverse":24.2025,"topk":16.4627,"topk_random":11.8797,"topk_timbal":6.6356,"topk_neural2pc":15.2667,"topk_scg":18.8201,"topk_bnc":0.0844,"topk_sssnet":17.4001,"topk_sponge":16.3964},
        0.4: {"topk_diverse":27.2882,"topk":16.7586,"topk_random":11.9859,"topk_timbal":7.0837,"topk_neural2pc":17.1138,"topk_scg":21.2419,"topk_bnc":-0.1432,"topk_sssnet":17.8389,"topk_sponge":20.0267},
        0.5: {"topk_diverse":30.4835,"topk":19.3426,"topk_random":14.3186,"topk_timbal":7.3727,"topk_neural2pc":18.5955,"topk_scg":22.7050,"topk_bnc":0.2974,"topk_sssnet":19.4642,"topk_sponge":21.6216},
        0.6: {"topk_diverse":33.0302,"topk":20.1212,"topk_random":18.5178,"topk_timbal":7.3056,"topk_neural2pc":20.8195,"topk_scg":25.3319,"topk_bnc":1.1655,"topk_sssnet":22.6225,"topk_sponge":23.9103},
        "avg": {"topk_diverse":29.6718,"topk":18.5291,"topk_random":13.5011,"topk_timbal":11.2633,"topk_neural2pc":21.2361,"topk_scg":21.6456,"topk_bnc":0.1988,"topk_sssnet":17.1929,"topk_sponge":17.8534},
    },
    0.25: {
        0.0: {"topk_diverse":47.1500,"topk":9.4300,"topk_random":47.1500,"topk_timbal":47.1500,"topk_neural2pc":47.1500,"topk_scg":47.1500,"topk_bnc":-0.1296,"topk_sssnet":47.1500,"topk_sponge":47.1500},
        0.1: {"topk_diverse":27.0243,"topk":15.0236,"topk_random":11.6498,"topk_timbal":5.5118,"topk_neural2pc":14.9772,"topk_scg":17.3296,"topk_bnc":-0.3479,"topk_sssnet":11.1514,"topk_sponge":14.5753},
        0.2: {"topk_diverse":24.0683,"topk":16.5298,"topk_random":12.3213,"topk_timbal":5.7255,"topk_neural2pc":17.2889,"topk_scg":16.9880,"topk_bnc":0.0808,"topk_sssnet":11.7230,"topk_sponge":14.9773},
        0.3: {"topk_diverse":25.4154,"topk":16.8856,"topk_random":12.7610,"topk_timbal":6.4686,"topk_neural2pc":16.9666,"topk_scg":18.2494,"topk_bnc":0.8696,"topk_sssnet":15.6118,"topk_sponge":17.7555},
        0.4: {"topk_diverse":27.8437,"topk":16.3229,"topk_random":15.5049,"topk_timbal":7.4516,"topk_neural2pc":16.9959,"topk_scg":20.3562,"topk_bnc":0.1735,"topk_sssnet":15.1605,"topk_sponge":19.4370},
        0.5: {"topk_diverse":29.4326,"topk":18.8350,"topk_random":14.1122,"topk_timbal":7.6069,"topk_neural2pc":19.0512,"topk_scg":23.3618,"topk_bnc":0.5930,"topk_sssnet":19.2587,"topk_sponge":21.3260},
        0.6: {"topk_diverse":32.7717,"topk":21.3881,"topk_random":15.2025,"topk_timbal":8.0754,"topk_neural2pc":20.7949,"topk_scg":25.7470,"topk_bnc":0.0904,"topk_sssnet":21.7478,"topk_sponge":24.4983},
        "avg": {"topk_diverse":30.5294,"topk":16.3450,"topk_random":13.6965,"topk_timbal":12.5700,"topk_neural2pc":21.8892,"topk_scg":24.1688,"topk_bnc":0.1900,"topk_sssnet":16.1084,"topk_sponge":18.7373},
    },
    0.5: {
        0.0: {"topk_diverse":53.6167,"topk":10.7233,"topk_random":53.6167,"topk_timbal":53.6167,"topk_neural2pc":53.6167,"topk_scg":53.6167,"topk_bnc":0.0982,"topk_sssnet":7.4224,"topk_sponge":53.6167},
        0.1: {"topk_diverse":33.4666,"topk":16.5386,"topk_random":13.0860,"topk_timbal":5.7504,"topk_neural2pc":16.6349,"topk_scg":31.0167,"topk_bnc":-0.1106,"topk_sssnet":15.3564,"topk_sponge":17.6418},
        0.2: {"topk_diverse":25.6304,"topk":17.9217,"topk_random":13.5201,"topk_timbal":6.2598,"topk_neural2pc":17.4180,"topk_scg":16.7514,"topk_bnc":0.2888,"topk_sssnet":15.9039,"topk_sponge":16.3230},
        0.3: {"topk_diverse":24.4534,"topk":18.4247,"topk_random":12.7219,"topk_timbal":6.6574,"topk_neural2pc":15.4227,"topk_scg":18.3753,"topk_bnc":0.4116,"topk_sssnet":15.7285,"topk_sponge":16.9264},
        0.4: {"topk_diverse":25.9648,"topk":17.0213,"topk_random":13.4031,"topk_timbal":7.1206,"topk_neural2pc":17.8986,"topk_scg":20.2743,"topk_bnc":1.2805,"topk_sssnet":17.3343,"topk_sponge":19.7613},
        0.5: {"topk_diverse":30.2165,"topk":18.1387,"topk_random":13.2393,"topk_timbal":7.9399,"topk_neural2pc":18.9111,"topk_scg":23.1781,"topk_bnc":-0.4372,"topk_sssnet":20.2759,"topk_sponge":21.2703},
        0.6: {"topk_diverse":33.1506,"topk":21.6792,"topk_random":19.4200,"topk_timbal":8.3195,"topk_neural2pc":21.1002,"topk_scg":26.3024,"topk_bnc":0.9844,"topk_sssnet":1.4280,"topk_sponge":23.6682},
        "avg": {"topk_diverse":32.3570,"topk":17.2068,"topk_random":14.0592,"topk_timbal":13.6663,"topk_neural2pc":23.0003,"topk_scg":29.2164,"topk_bnc":0.3594,"topk_sssnet":13.3499,"topk_sponge":19.4724},
    },
    0.75: {
        0.0: {"topk_diverse":55.3500,"topk":11.0700,"topk_random":10.9538,"topk_timbal":55.3500,"topk_neural2pc":55.3500,"topk_scg":55.3500,"topk_bnc":0.2489,"topk_sssnet":4.4280,"topk_sponge":19.6280},
        0.1: {"topk_diverse":34.0306,"topk":16.8204,"topk_random":12.3132,"topk_timbal":5.3886,"topk_neural2pc":16.9522,"topk_scg":31.4051,"topk_bnc":0.0709,"topk_sssnet":4.0640,"topk_sponge":16.5432},
        0.2: {"topk_diverse":25.3797,"topk":18.6118,"topk_random":13.2206,"topk_timbal":6.2383,"topk_neural2pc":18.2657,"topk_scg":16.1327,"topk_bnc":-0.3393,"topk_sssnet":14.3696,"topk_sponge":14.1864},
        0.3: {"topk_diverse":26.3361,"topk":19.3998,"topk_random":13.2652,"topk_timbal":6.9190,"topk_neural2pc":19.9320,"topk_scg":18.2888,"topk_bnc":0.7141,"topk_sssnet":16.7939,"topk_sponge":16.6884},
        0.4: {"topk_diverse":27.0468,"topk":17.1067,"topk_random":13.1517,"topk_timbal":7.6990,"topk_neural2pc":17.7746,"topk_scg":20.2691,"topk_bnc":0.6413,"topk_sssnet":15.2465,"topk_sponge":19.6375},
        0.5: {"topk_diverse":30.7408,"topk":18.7025,"topk_random":17.8793,"topk_timbal":7.4229,"topk_neural2pc":18.7560,"topk_scg":23.8439,"topk_bnc":1.2139,"topk_sssnet":None,"topk_sponge":21.0407},  # "-" treated as None
        0.6: {"topk_diverse":32.6275,"topk":21.1605,"topk_random":16.2356,"topk_timbal":7.4894,"topk_neural2pc":20.3829,"topk_scg":25.7007,"topk_bnc":1.7037,"topk_sssnet":20.7325,"topk_sponge":23.8107},
        "avg": {"topk_diverse":33.0731,"topk":17.5531,"topk_random":13.8599,"topk_timbal":13.7867,"topk_neural2pc":23.9162,"topk_scg":29.4272,"topk_bnc":0.6076,"topk_sssnet":12.6057,"topk_sponge":18.7907},
    },
    1.0: {
        0.0: {"topk_diverse":39.0000,"topk":7.8000,"topk_random":7.8000,"topk_timbal":39.0000,"topk_neural2pc":39.0000,"topk_scg":39.0000,"topk_bnc":-0.0480,"topk_sssnet":1.5600,"topk_sponge":8.4082},
        0.1: {"topk_diverse":23.4298,"topk":13.6532,"topk_random":8.9562,"topk_timbal":5.3593,"topk_neural2pc":14.3892,"topk_scg":14.6129,"topk_bnc":-0.0692,"topk_sssnet":8.7029,"topk_sponge":12.9087},
        0.2: {"topk_diverse":21.5280,"topk":15.9918,"topk_random":11.1954,"topk_timbal":6.2734,"topk_neural2pc":16.3768,"topk_scg":14.4071,"topk_bnc":-0.0375,"topk_sssnet":13.4658,"topk_sponge":13.7619},
        0.3: {"topk_diverse":23.3401,"topk":14.7238,"topk_random":11.3595,"topk_timbal":6.8799,"topk_neural2pc":14.0609,"topk_scg":18.0208,"topk_bnc":0.7303,"topk_sssnet":15.2140,"topk_sponge":16.9700},
        0.4: {"topk_diverse":27.1155,"topk":16.0430,"topk_random":15.0798,"topk_timbal":7.3423,"topk_neural2pc":17.0686,"topk_scg":20.9140,"topk_bnc":0.8493,"topk_sssnet":18.5303,"topk_sponge":19.3044},
        0.5: {"topk_diverse":29.7231,"topk":20.1341,"topk_random":14.1575,"topk_timbal":7.6253,"topk_neural2pc":18.6453,"topk_scg":23.0792,"topk_bnc":0.5683,"topk_sssnet":19.8758,"topk_sponge":21.6436},
        0.6: {"topk_diverse":32.8122,"topk":20.3628,"topk_random":15.3455,"topk_timbal":7.5794,"topk_neural2pc":19.9043,"topk_scg":25.2099,"topk_bnc":0.8737,"topk_sssnet":24.1644,"topk_sponge":23.2202},
        "avg": {"topk_diverse":28.1355,"topk":15.5298,"topk_random":11.9848,"topk_timbal":11.4371,"topk_neural2pc":19.9207,"topk_scg":22.1777,"topk_bnc":0.4096,"topk_sssnet":14.5019,"topk_sponge":16.6024},
    },
}

def _get_method_styles(methods):
    """Get consistent styling for different methods"""
    markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 'X']
    
    styles = {}
    for i, method in enumerate(methods):
        styles[method] = {
            'color': fixed_colors.get(method, '#000000'),  # Use fixed colors, fallback to black
            'marker': markers[i % len(markers)],
            'markersize': 12,
            'linewidth': 3
        }
    return styles

def plot_f1_vs_eta(rho_value, data, methods, algorithm_names, outfile, include_legend=True):
    """Plot F1 scores vs eta for a specific rho value"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    plt.figure(figsize=(7, 5))
    
    # Get eta values (excluding 'avg')
    eta_values = [eta for eta in data[rho_value].keys() if eta != 'avg']
    eta_values = sorted(eta_values)
    
    method_styles = _get_method_styles(methods)
    
    for method in methods:
        f1_scores = []
        valid_etas = []
        
        for eta in eta_values:
            value = data[rho_value][eta].get(method)
            if value is not None:
                f1_scores.append(value)
                valid_etas.append(eta)
        
        if f1_scores:  # Only plot if we have data
            style = method_styles.get(method, {})
            plt.plot(
                valid_etas,
                f1_scores,
                marker=style.get('marker', 'o'),
                markersize=style.get('markersize', 10),
                linewidth=style.get('linewidth', 3),
                color=style.get('color', None),
                label=algorithm_names.get(method, method)
            )
    
    plt.xlabel('$\eta$', fontsize=25)
    plt.ylabel('F1 Score', fontsize=25)
    plt.tick_params(axis='both', which='major', labelsize=25)
    plt.grid(True, linestyle='--', alpha=0.3)
    
    if include_legend:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        # Remove legend for separate legend file
        plt.legend().set_visible(False)
    
    plt.tight_layout()
    
    # Ensure output directory exists
    out_dir = os.path.dirname(outfile)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()

def plot_polarity_vs_eta(rho_value, polarity_data, methods, algorithm_names, outfile, include_legend=True):
    """Plot polarity scores vs eta for a specific rho value"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    plt.figure(figsize=(7, 5))
    
    # Get eta values (excluding 'avg')
    eta_values = [eta for eta in polarity_data[rho_value].keys() if eta != 'avg']
    eta_values = sorted(eta_values)
    
    method_styles = _get_method_styles(methods)
    
    for method in methods:
        polarity_scores = []
        valid_etas = []
        
        for eta in eta_values:
            value = polarity_data[rho_value][eta].get(method)
            if value is not None:
                polarity_scores.append(value)
                valid_etas.append(eta)
        
        if polarity_scores:  # Only plot if we have data
            style = method_styles.get(method, {})
            plt.plot(
                valid_etas,
                polarity_scores,
                marker=style.get('marker', 'o'),
                markersize=style.get('markersize', 10),
                linewidth=style.get('linewidth', 3),
                color=style.get('color', None),
                label=algorithm_names.get(method, method)
            )
    
    plt.xlabel('$\eta$', fontsize=25)
    plt.ylabel('Polarity', fontsize=25)
    plt.tick_params(axis='both', which='major', labelsize=25)
    #plt.title(f'Polarity Score vs Eta for ρ = {rho_value}', fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.3)
    
    if include_legend:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        # Remove legend for separate legend file
        plt.legend().set_visible(False)
    
    plt.tight_layout()
    
    # Ensure output directory exists
    out_dir = os.path.dirname(outfile)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()

def plot_average_ranks(avg_rank_by_k, methods, title, ylabel, outfile, allowed_k_values=None, method_styles=None):
    # Prepare data
    if allowed_k_values is None:
        k_values = sorted(avg_rank_by_k.keys())
    else:
        # Keep order of allowed_k_values and include only those present
        present = set(avg_rank_by_k.keys())
        k_values = [k for k in allowed_k_values if k in present]
    # For consistent legend order use provided methods list
    plt.figure(figsize=(5.0, 3.2))
    positions = list(range(len(k_values)))
    if method_styles is None:
        method_styles = _get_method_styles(methods)
    methods = ["topk", "topk_random", "topk_timbal", "topk_neural2pc", 
             "topk_scg", "topk_bnc", "topk_sssnet", "topk_sponge", "topk_diverse"]
    for method in methods:
        y = []
        x = []
        for idx, k in enumerate(k_values):
            r = avg_rank_by_k.get(k, {}).get(method)
            if isinstance(r, (int, float)) and r is not None:
                x.append(positions[idx])
                y.append(r)
        if x:
            style = method_styles.get(method, {})
            plt.plot(
                x,
                y,
                marker=style.get('marker', 'o'),
                markersize=style.get('markersize', 15),
                linewidth=style.get('linewidth', 15),
                color=style.get('color', None),
                label=method,
            )
    #plt.title(title, fontsize=10)
    plt.xlabel('k', fontsize=19)
    plt.ylabel(ylabel, fontsize=19)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.margins(x=0.03, y=0.05)
    if k_values:
        plt.xticks(positions, k_values, fontsize=19)
    plt.yticks(fontsize=19)
    plt.tick_params(axis='both', which='major', labelsize=19)
    # Legend intentionally omitted; a standalone legend PDF is produced separately
    plt.tight_layout(pad=0.2)
    # Ensure output directory exists
    out_dir = os.path.dirname(outfile)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()

def create_legend_file(methods, algorithm_names, outfile):
    """Create a separate legend file"""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    
    # Create a figure just for the legend
    fig, ax = plt.subplots(figsize=(6, 2))
    
    method_styles = _get_method_styles(methods)
    
    # Create legend patches
    legend_patches = []
    for method in methods:
        style = method_styles.get(method, {})
        patch = mpatches.Patch(
            color=style.get('color', 'black'),
            label=algorithm_names.get(method, method)
        )
        legend_patches.append(patch)
    
    # Create legend
    legend = ax.legend(handles=legend_patches, loc='center', fontsize=19, ncol=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Ensure output directory exists
    out_dir = os.path.dirname(outfile)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    plt.savefig(outfile, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()

if __name__ == "__main__":
    # Generate plots for all rho values
    rho_values = [0.0, 0.25, 0.5, 0.75]
    
    # Create output directory
    output_dir = "/afs/enea.it/por/user/tagarell/private/topK-2PC/plots"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create separate legend file
    legend_outfile = os.path.join(output_dir, "legend.pdf")
    create_legend_file(METHODS, algorithm_names, legend_outfile)
    print(f"Legend saved to: {legend_outfile}")
    
    # Generate plots for each rho value
    for rho_value in rho_values:
        print(f"\nGenerating plots for ρ = {rho_value}")
        
        # Plot F1 scores vs eta (without legend)
        f1_outfile = os.path.join(output_dir, f"f1_vs_eta_rho_{rho_value}.pdf")
        plot_f1_vs_eta(rho_value, data, METHODS, algorithm_names, f1_outfile, include_legend=False)
        print(f"F1 plot saved to: {f1_outfile}")
        
        # Plot polarity scores vs eta (without legend)
        polarity_outfile = os.path.join(output_dir, f"polarity_vs_eta_rho_{rho_value}.pdf")
        plot_polarity_vs_eta(rho_value, polarity, METHODS, algorithm_names, polarity_outfile, include_legend=False)
        print(f"Polarity plot saved to: {polarity_outfile}")
    
    print(f"\nAll plots generated successfully in: {output_dir}")

