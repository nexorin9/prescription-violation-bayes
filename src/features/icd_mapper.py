"""ICD-10 and Medical Insurance Code Mapper.

This module provides mappings between ICD-10 diagnosis codes, medical insurance
drug codes, and service item codes used in Chinese hospitals.

It supports cross-system data alignment for prescription analysis.
"""

import json
import os
from typing import Dict, List, Optional, Any
from pathlib import Path


class ICDMapper:
    """Mapper for ICD-10 codes to standardized concept names.

    Provides functionality to:
    - Map ICD-10 codes to disease names and categories
    - Get body system affected by a code
    - Determine if a code represents chronic/infectious disease
    """

    def __init__(self, mapping_file: Optional[str] = None):
        """Initialize ICD mapper.

        Args:
            mapping_file: Path to ICD-10 mapping JSON file.
                         If None, uses built-in default mapping.
        """
        self._mapping: Dict[str, Dict[str, Any]] = {}
        if mapping_file and os.path.exists(mapping_file):
            with open(mapping_file, 'r', encoding='utf-8') as f:
                self._mapping = json.load(f)
        else:
            self._mapping = self._get_default_mapping()

    def _get_default_mapping(self) -> Dict[str, Dict[str, Any]]:
        """Return default ICD-10 mapping."""
        return {
            "A00": {"code": "A00", "name": "霍乱", "category": "传染病", "system": "消化系统"},
            "A01": {"code": "A01", "name": "伤寒和副伤寒", "category": "传染病", "system": "消化系统"},
            "A09": {"code": "A09", "name": "传染性腹泻", "category": "传染病", "system": "消化系统"},
            "B01": {"code": "B01", "name": "水痘", "category": "病毒性感染", "system": "皮肤"},
            "B02": {"code": "B02", "name": "带状疱疹", "category": "病毒性感染", "system": "皮肤"},
            "B05": {"code": "B05", "name": "麻疹", "category": "传染病", "system": "呼吸系统"},
            "B15": {"code": "B15", "name": "甲型病毒性肝炎", "category": "病毒性肝炎", "system": "消化系统"},
            "B16": {"code": "B16", "name": "乙型病毒性肝炎", "category": "病毒性肝炎", "system": "消化系统"},
            "B18": {"code": "B18", "name": "慢性病毒性肝炎", "category": "病毒性肝炎", "system": "消化系统"},
            "C00": {"code": "C00", "name": "唇恶性肿瘤", "category": "恶性肿瘤", "system": "消化系统"},
            "C15": {"code": "C15", "name": "食管恶性肿瘤", "category": "恶性肿瘤", "system": "消化系统"},
            "C16": {"code": "C16", "name": "胃恶性肿瘤", "category": "恶性肿瘤", "system": "消化系统"},
            "C18": {"code": "C18", "name": "结肠恶性肿瘤", "category": "恶性肿瘤", "system": "消化系统"},
            "C34": {"code": "C34", "name": "支气管和肺恶性肿瘤", "category": "恶性肿瘤", "system": "呼吸系统"},
            "C50": {"code": "C50", "name": "乳腺恶性肿瘤", "category": "恶性肿瘤", "system": "乳腺"},
            "C53": {"code": "C53", "name": "宫颈恶性肿瘤", "category": "恶性肿瘤", "system": "生殖系统"},
            "C61": {"code": "C61", "name": "前列腺恶性肿瘤", "category": "恶性肿瘤", "system": "生殖系统"},
            "C67": {"code": "C67", "name": "膀胱恶性肿瘤", "category": "恶性肿瘤", "system": "泌尿系统"},
            "D50": {"code": "D50", "name": "缺铁性贫血", "category": "血液系统疾病", "system": "血液系统"},
            "D64": {"code": "D64", "name": "其他贫血", "category": "血液系统疾病", "system": "血液系统"},
            "E10": {"code": "E10", "name": "1型糖尿病", "category": "内分泌疾病", "system": "代谢系统"},
            "E11": {"code": "E11", "name": "2型糖尿病", "category": "内分泌疾病", "system": "代谢系统"},
            "E14": {"code": "E14", "name": "糖尿病", "category": "内分泌疾病", "system": "代谢系统"},
            "E78": {"code": "E78", "name": "脂蛋白代谢紊乱", "category": "代谢疾病", "system": "代谢系统"},
            "E79": {"code": "E79", "name": "尿酸代谢紊乱", "category": "代谢疾病", "system": "代谢系统"},
            "F10": {"code": "F10", "name": "酒精使用相关障碍", "category": "精神障碍", "system": "神经系统"},
            "F20": {"code": "F20", "name": "精神分裂症", "category": "精神障碍", "system": "神经系统"},
            "F32": {"code": "F32", "name": "抑郁发作", "category": "情感障碍", "system": "神经系统"},
            "F33": {"code": "F33", "name": "复发性抑郁障碍", "category": "情感障碍", "system": "神经系统"},
            "F41": {"code": "F41", "name": "其他焦虑障碍", "category": "焦虑障碍", "system": "神经系统"},
            "G20": {"code": "G20", "name": "帕金森病", "category": "神经系统疾病", "system": "神经系统"},
            "G30": {"code": "G30", "name": "阿尔茨海默病", "category": "神经系统疾病", "system": "神经系统"},
            "G40": {"code": "G40", "name": "癫痫", "category": "神经系统疾病", "system": "神经系统"},
            "G43": {"code": "G43", "name": "偏头痛", "category": "头痛", "system": "神经系统"},
            "H10": {"code": "H10", "name": "结膜炎", "category": "眼表疾病", "system": "眼"},
            "H25": {"code": "H25", "name": "老年性白内障", "category": "晶状体疾病", "system": "眼"},
            "H66": {"code": "H66", "name": "化脓性中耳炎", "category": "中耳疾病", "system": "耳"},
            "I10": {"code": "I10", "name": "特发性高血压", "category": "心血管疾病", "system": "心血管系统"},
            "I20": {"code": "I20", "name": "心绞痛", "category": "冠心病", "system": "心血管系统"},
            "I21": {"code": "I21", "name": "急性心肌梗死", "category": "冠心病", "system": "心血管系统"},
            "I25": {"code": "I25", "name": "慢性缺血性心脏病", "category": "冠心病", "system": "心血管系统"},
            "I48": {"code": "I48", "name": "心房颤动", "category": "心律失常", "system": "心血管系统"},
            "I50": {"code": "I50", "name": "心力衰竭", "category": "心力衰竭", "system": "心血管系统"},
            "I63": {"code": "I63", "name": "脑梗死", "category": "脑血管病", "system": "神经系统"},
            "I64": {"code": "I64", "name": "卒中", "category": "脑血管病", "system": "神经系统"},
            "I70": {"code": "I70", "name": "动脉粥样硬化", "category": "血管疾病", "system": "心血管系统"},
            "I80": {"code": "I80", "name": "静脉血栓栓塞", "category": "血管疾病", "system": "心血管系统"},
            "I83": {"code": "I83", "name": "下肢静脉曲张", "category": "血管疾病", "system": "心血管系统"},
            "J00": {"code": "J00", "name": "急性鼻咽炎", "category": "上呼吸道感染", "system": "呼吸系统"},
            "J02": {"code": "J02", "name": "急性咽炎", "category": "上呼吸道感染", "system": "呼吸系统"},
            "J03": {"code": "J03", "name": "急性扁桃体炎", "category": "上呼吸道感染", "system": "呼吸系统"},
            "J06": {"code": "J06", "name": "上呼吸道感染", "category": "上呼吸道感染", "system": "呼吸系统"},
            "J11": {"code": "J11", "name": "流感", "category": "呼吸道感染", "system": "呼吸系统"},
            "J12": {"code": "J12", "name": "病毒性肺炎", "category": "肺炎", "system": "呼吸系统"},
            "J18": {"code": "J18", "name": "肺炎", "category": "肺炎", "system": "呼吸系统"},
            "J20": {"code": "J20", "name": "急性支气管炎", "category": "支气管疾病", "system": "呼吸系统"},
            "J30": {"code": "J30", "name": "变应性鼻炎", "category": "鼻部疾病", "system": "呼吸系统"},
            "J40": {"code": "J40", "name": "支气管炎", "category": "支气管疾病", "system": "呼吸系统"},
            "J44": {"code": "J44", "name": "慢性阻塞性肺病", "category": "慢性肺病", "system": "呼吸系统"},
            "J45": {"code": "J45", "name": "哮喘", "category": "呼吸系统疾病", "system": "呼吸系统"},
            "K00": {"code": "K00", "name": "牙齿发育和萌出异常", "category": "口腔疾病", "system": "消化系统"},
            "K02": {"code": "K02", "name": "龋齿", "category": "口腔疾病", "system": "消化系统"},
            "K04": {"code": "K04", "name": "牙髓和根尖周组织疾病", "category": "口腔疾病", "system": "消化系统"},
            "K20": {"code": "K20", "name": "食管炎", "category": "食管疾病", "system": "消化系统"},
            "K21": {"code": "K21", "name": "胃食管反流病", "category": "胃食管疾病", "system": "消化系统"},
            "K25": {"code": "K25", "name": "胃溃疡", "category": "胃十二指肠疾病", "system": "消化系统"},
            "K26": {"code": "K26", "name": "十二指肠溃疡", "category": "胃十二指肠疾病", "system": "消化系统"},
            "K29": {"code": "K29", "name": "胃炎和十二指肠炎", "category": "胃炎", "system": "消化系统"},
            "K30": {"code": "K30", "name": "功能性消化不良", "category": "功能性胃肠病", "system": "消化系统"},
            "K35": {"code": "K35", "name": "急性阑尾炎", "category": "阑尾疾病", "system": "消化系统"},
            "K40": {"code": "K40", "name": "腹股沟疝", "category": "疝", "system": "消化系统"},
            "K50": {"code": "K50", "name": "克罗恩病", "category": "炎症性肠病", "system": "消化系统"},
            "K51": {"code": "K51", "name": "溃疡性结肠炎", "category": "炎症性肠病", "system": "消化系统"},
            "K52": {"code": "K52", "name": "其他非感染性胃肠炎和结肠炎", "category": "胃肠炎", "system": "消化系统"},
            "K70": {"code": "K70", "name": "酒精性肝病", "category": "肝病", "system": "消化系统"},
            "K72": {"code": "K72", "name": "肝功能衰竭", "category": "肝病", "system": "消化系统"},
            "K74": {"code": "K74", "name": "肝纤维化和肝硬化", "category": "肝病", "system": "消化系统"},
            "K76": {"code": "K76", "name": "其他肝病", "category": "肝病", "system": "消化系统"},
            "K80": {"code": "K80", "name": "胆石症", "category": "胆道疾病", "system": "消化系统"},
            "K81": {"code": "K81", "name": "胆囊炎", "category": "胆道疾病", "system": "消化系统"},
            "K85": {"code": "K85", "name": "急性胰腺炎", "category": "胰腺疾病", "system": "消化系统"},
            "K86": {"code": "K86", "name": "胰腺其他疾病", "category": "胰腺疾病", "system": "消化系统"},
            "L02": {"code": "L02", "name": "皮肤脓肿", "category": "皮肤感染", "system": "皮肤"},
            "L03": {"code": "L03", "name": "蜂窝织炎", "category": "皮肤感染", "system": "皮肤"},
            "L08": {"code": "L08", "name": "皮肤和皮下组织其他局部感染", "category": "皮肤感染", "system": "皮肤"},
            "L20": {"code": "L20", "name": "特应性皮炎", "category": "皮炎", "system": "皮肤"},
            "L23": {"code": "L23", "name": "过敏性接触性皮炎", "category": "皮炎", "system": "皮肤"},
            "L30": {"code": "L30", "name": "其他皮炎", "category": "皮炎", "system": "皮肤"},
            "L40": {"code": "L40", "name": "银屑病", "category": "皮肤病", "system": "皮肤"},
            "L50": {"code": "L50", "name": "荨麻疹", "category": "皮肤疾病", "system": "皮肤"},
            "M05": {"code": "M05", "name": "类风湿性关节炎", "category": "风湿性疾病", "system": "肌肉骨骼系统"},
            "M06": {"code": "M06", "name": "其他类风湿性关节炎", "category": "风湿性疾病", "system": "肌肉骨骼系统"},
            "M10": {"code": "M10", "name": "痛风", "category": "代谢性疾病", "system": "肌肉骨骼系统"},
            "M15": {"code": "M15", "name": "多关节炎", "category": "关节疾病", "system": "肌肉骨骼系统"},
            "M16": {"code": "M16", "name": "骨关节炎", "category": "关节疾病", "system": "肌肉骨骼系统"},
            "M17": {"code": "M17", "name": "膝关节骨关节炎", "category": "关节疾病", "system": "肌肉骨骼系统"},
            "M19": {"code": "M19", "name": "其他骨关节炎", "category": "关节疾病", "system": "肌肉骨骼系统"},
            "M32": {"code": "M32", "name": "系统性红斑狼疮", "category": "自身免疫病", "system": "结缔组织"},
            "M54": {"code": "M54", "name": "背痛", "category": "脊柱疾病", "system": "肌肉骨骼系统"},
            "M79": {"code": "M79", "name": "其他软组织疾病", "category": "软组织疾病", "system": "肌肉骨骼系统"},
            "N10": {"code": "N10", "name": "急性肾盂肾炎", "category": "泌尿系统感染", "system": "泌尿系统"},
            "N11": {"code": "N11", "name": "慢性肾盂肾炎", "category": "泌尿系统感染", "system": "泌尿系统"},
            "N18": {"code": "N18", "name": "慢性肾脏病", "category": "慢性肾病", "system": "泌尿系统"},
            "N19": {"code": "N19", "name": "未特指的肾功能衰竭", "category": "肾功能衰竭", "system": "泌尿系统"},
            "N20": {"code": "N20", "name": "肾结石", "category": "泌尿系统结石", "system": "泌尿系统"},
            "N39": {"code": "N39", "name": "其他泌尿系统疾病", "category": "泌尿系统疾病", "system": "泌尿系统"},
            "N40": {"code": "N40", "name": "良性前列腺增生", "category": "前列腺疾病", "system": "生殖系统"},
            "N63": {"code": "N63", "name": "乳房肿块", "category": "乳腺疾病", "system": "乳腺"},
            "N80": {"code": "N80", "name": "子宫内膜异位症", "category": "妇科疾病", "system": "生殖系统"},
            "R50": {"code": "R50", "name": "发热", "category": "症状", "system": "全身"},
            "R51": {"code": "R51", "name": "头痛", "category": "症状", "system": "神经系统"},
            "R52": {"code": "R52", "name": "疼痛", "category": "症状", "system": "全身"},
            "R53": {"code": "R53", "name": "不适和疲劳", "category": "症状", "system": "全身"},
            "R56": {"code": "R56", "name": "惊厥", "category": "症状", "system": "神经系统"},
            "R73": {"code": "R73", "name": "血糖升高", "category": "代谢症状", "system": "代谢系统"},
            "S00": {"code": "S00", "name": "头部浅表损伤", "category": "损伤", "system": "损伤"},
            "S22": {"code": "S22", "name": "肋骨或胸骨骨折", "category": "损伤", "system": "损伤"},
            "S42": {"code": "S42", "name": "肩部和上臂骨折", "category": "损伤", "system": "损伤"},
            "S72": {"code": "S72", "name": "股骨骨折", "category": "损伤", "system": "损伤"},
            "S82": {"code": "S82", "name": "小腿骨折", "category": "损伤", "system": "损伤"},
            "T78": {"code": "T78", "name": "不良反应", "category": "中毒", "system": "全身"},
            "T88": {"code": "T88", "name": "手术和治疗的并发症", "category": "并发症", "system": "全身"},
            "Z00": {"code": "Z00", "name": "一般检查", "category": "健康状态", "system": "健康状态"},
            "Z23": {"code": "Z23", "name": "免疫接种", "category": "预防措施", "system": "健康状态"},
            "Z34": {"code": "Z34", "name": "正常妊娠监督", "category": "妊娠", "system": "生殖系统"},
            "Z51": {"code": "Z51", "name": "其他医疗照顾", "category": "医疗照顾", "system": "健康状态"},
        }

    def map_icd10(self, code: str) -> Optional[Dict[str, Any]]:
        """Map an ICD-10 code to standardized information.

        Args:
            code: ICD-10 code (e.g., 'E11', 'I10', 'J18.9')

        Returns:
            Dictionary with code, name, category, system or None if not found
        """
        # Normalize code (remove dots, uppercase)
        normalized = code.replace('.', '').upper()

        # Direct lookup
        if normalized in self._mapping:
            return self._mapping[normalized].copy()

        # Try prefix match (for codes like J189 -> J18)
        if len(normalized) > 3:
            prefix = normalized[:3]
            if prefix in self._mapping:
                info = self._mapping[prefix].copy()
                info['exact_code'] = normalized
                return info

        return None

    def get_disease_name(self, code: str) -> Optional[str]:
        """Get disease name for an ICD code."""
        info = self.map_icd10(code)
        return info.get('name') if info else None

    def get_category(self, code: str) -> Optional[str]:
        """Get disease category for an ICD code."""
        info = self.map_icd10(code)
        return info.get('category') if info else None

    def get_body_system(self, code: str) -> Optional[str]:
        """Get body system affected by an ICD code."""
        info = self.map_icd10(code)
        return info.get('system') if info else None

    def is_chronic(self, code: str) -> bool:
        """Check if the code represents a chronic disease."""
        category = self.get_category(code)
        if not category:
            return False
        chronic_categories = {'慢性病', '内分泌疾病', '心血管疾病', '慢性肾病'}
        return category in chronic_categories

    def is_infectious(self, code: str) -> bool:
        """Check if the code represents an infectious disease."""
        category = self.get_category(code)
        if not category:
            return False
        return category in {'传染病', '病毒性感染', '上呼吸道感染', '肺炎', '胃肠炎', '皮肤感染', '泌尿系统感染'}


class InsuranceCodeMapper:
    """Mapper for medical insurance codes to standardized information.

    Provides functionality to:
    - Map insurance drug codes to names, categories, reimbursement
    - Map insurance service item codes to names, prices, reimbursement
    - Find drugs by name search
    """

    def __init__(self, drug_mapping_file: Optional[str] = None,
                 service_mapping_file: Optional[str] = None):
        """Initialize insurance code mapper.

        Args:
            drug_mapping_file: Path to drug mapping JSON file
            service_mapping_file: Path to service item mapping JSON file
        """
        self._drug_mapping: Dict[str, Dict[str, Any]] = {}
        self._service_mapping: Dict[str, Dict[str, Any]] = {}

        if drug_mapping_file and os.path.exists(drug_mapping_file):
            with open(drug_mapping_file, 'r', encoding='utf-8') as f:
                self._drug_mapping = json.load(f)
        else:
            self._drug_mapping = self._get_default_drug_mapping()

        if service_mapping_file and os.path.exists(service_mapping_file):
            with open(service_mapping_file, 'r', encoding='utf-8') as f:
                self._service_mapping = json.load(f)
        else:
            self._service_mapping = self._get_default_service_mapping()

    def _get_default_drug_mapping(self) -> Dict[str, Dict[str, Any]]:
        """Return default medical insurance drug mapping."""
        return {
            "metformin": {
                "name": "二甲双胍",
                "category": "口服降糖药",
                "reimbursement": "甲类",
                "atc_code": "A10BA02",
                "keywords": ["二甲双胍", "metformin", "格华止"]
            },
            "glipizide": {
                "name": "格列吡嗪",
                "category": "口服降糖药",
                "reimbursement": "甲类",
                "atc_code": "A10BB07",
                "keywords": ["格列吡嗪", "glipizide"]
            },
            "amlodipine": {
                "name": "氨氯地平",
                "category": "钙通道阻滞剂",
                "reimbursement": "甲类",
                "atc_code": "C08CA01",
                "keywords": ["氨氯地平", "amlodipine", "络活喜"]
            },
            "nifedipine": {
                "name": "硝苯地平",
                "category": "钙通道阻滞剂",
                "reimbursement": "甲类",
                "atc_code": "C08CA05",
                "keywords": ["硝苯地平", "nifedipine", "心痛定"]
            },
            "losartan": {
                "name": "氯沙坦",
                "category": "ARB降压药",
                "reimbursement": "乙类",
                "atc_code": "C09CA01",
                "keywords": ["氯沙坦", "losartan", "科素亚"]
            },
            "atorvastatin": {
                "name": "阿托伐他汀",
                "category": "他汀类调脂药",
                "reimbursement": "乙类",
                "atc_code": "C10AA05",
                "keywords": ["阿托伐他汀", "atorvastatin", "立普妥"]
            },
            "rosuvastatin": {
                "name": "瑞舒伐他汀",
                "category": "他汀类调脂药",
                "reimbursement": "乙类",
                "atc_code": "C10AA07",
                "keywords": ["瑞舒伐他汀", "rosuvastatin", "可特"]
            },
            "omeprazole": {
                "name": "奥美拉唑",
                "category": "质子泵抑制剂",
                "reimbursement": "甲类",
                "atc_code": "A02BC01",
                "keywords": ["奥美拉唑", "omeprazole", "洛赛克"]
            },
            "pantoprazole": {
                "name": "泮托拉唑",
                "category": "质子泵抑制剂",
                "reimbursement": "乙类",
                "atc_code": "A02BC02",
                "keywords": ["泮托拉唑", "pantoprazole"]
            },
            "metoprolol": {
                "name": "美托洛尔",
                "category": "β受体阻滞剂",
                "reimbursement": "甲类",
                "atc_code": "C07AB02",
                "keywords": ["美托洛尔", "metoprolol", "倍他乐克"]
            },
            "bisoprolol": {
                "name": "比索洛尔",
                "category": "β受体阻滞剂",
                "reimbursement": "乙类",
                "atc_code": "C07AB07",
                "keywords": ["比索洛尔", "bisoprolol", "康忻"]
            },
            "warfarin": {
                "name": "华法林",
                "category": "抗凝药",
                "reimbursement": "甲类",
                "atc_code": "B01AA03",
                "keywords": ["华法林", "warfarin"]
            },
            "aspirin": {
                "name": "阿司匹林",
                "category": "抗血小板药",
                "reimbursement": "甲类",
                "atc_code": "N02BA01",
                "keywords": ["阿司匹林", "aspirin", "拜阿司匹灵"]
            },
            "clopidogrel": {
                "name": "氯吡格雷",
                "category": "抗血小板药",
                "reimbursement": "乙类",
                "atc_code": "B01AC04",
                "keywords": ["氯吡格雷", "clopidogrel", "波立维"]
            },
            "levothyroxine": {
                "name": "左甲状腺素",
                "category": "甲状腺药",
                "reimbursement": "甲类",
                "atc_code": "H03AA01",
                "keywords": ["左甲状腺素", "优甲乐", "levothyroxine"]
            },
            "prednisone": {
                "name": "泼尼松",
                "category": "糖皮质激素",
                "reimbursement": "甲类",
                "atc_code": "H02AB06",
                "keywords": ["泼尼松", "prednisone"]
            },
            "methylprednisolone": {
                "name": "甲泼尼龙",
                "category": "糖皮质激素",
                "reimbursement": "乙类",
                "atc_code": "H02AB04",
                "keywords": ["甲泼尼龙", "methylprednisolone", "美卓乐"]
            },
            "ceftriaxone": {
                "name": "头孢曲松",
                "category": "抗生素",
                "reimbursement": "乙类",
                "atc_code": "J01DD04",
                "keywords": ["头孢曲松", "ceftriaxone", "罗氏芬"]
            },
            "azithromycin": {
                "name": "阿奇霉素",
                "category": "大环内酯抗生素",
                "reimbursement": "乙类",
                "atc_code": "J01FA10",
                "keywords": ["阿奇霉素", "azithromycin", "希舒美"]
            },
            "levofloxacin": {
                "name": "左氧氟沙星",
                "category": "喹诺酮抗生素",
                "reimbursement": "乙类",
                "atc_code": "J01MA12",
                "keywords": ["左氧氟沙星", "levofloxacin", "可乐必妥"]
            },
            "metronidazole": {
                "name": "甲硝唑",
                "category": "抗厌氧菌药",
                "reimbursement": "甲类",
                "atc_code": "J01XD01",
                "keywords": ["甲硝唑", "metronidazole"]
            },
            "insulin": {
                "name": "胰岛素",
                "category": "降糖药",
                "reimbursement": "甲类",
                "atc_code": "A10AB",
                "keywords": ["胰岛素", "insulin"]
            },
            "novolin": {
                "name": "诺和灵",
                "category": "胰岛素",
                "reimbursement": "甲类",
                "atc_code": "A10AB01",
                "keywords": ["诺和灵", "诺和诺德", "novolin"]
            },
            "humalog": {
                "name": "赖脯胰岛素",
                "category": "胰岛素类似物",
                "reimbursement": "乙类",
                "atc_code": "A10AB04",
                "keywords": ["赖脯胰岛素", "humalog", "优泌乐"]
            },
            "lantus": {
                "name": "甘精胰岛素",
                "category": "胰岛素类似物",
                "reimbursement": "乙类",
                "atc_code": "A10AE04",
                "keywords": ["甘精胰岛素", "lantus", "来得时"]
            },
            "ibuprofen": {
                "name": "布洛芬",
                "category": "NSAIDs",
                "reimbursement": "甲类",
                "atc_code": "M01AE01",
                "keywords": ["布洛芬", "ibuprofen", "芬必得"]
            },
            "paracetamol": {
                "name": "对乙酰氨基酚",
                "category": "解热镇痛药",
                "reimbursement": "甲类",
                "atc_code": "N02BE01",
                "keywords": ["对乙酰氨基酚", "paracetamol", "泰诺林"]
            },
            "omeprazole_inj": {
                "name": "注射用奥美拉唑",
                "category": "质子泵抑制剂",
                "reimbursement": "乙类",
                "atc_code": "A02BC01",
                "keywords": ["注射用奥美拉唑", "奥美拉唑针"]
            },
            "ondansetron": {
                "name": "昂丹司琼",
                "category": "止吐药",
                "reimbursement": "乙类",
                "atc_code": "A04AA01",
                "keywords": ["昂丹司琼", "ondansetron", "枢复宁"]
            },
        }

    def _get_default_service_mapping(self) -> Dict[str, Dict[str, Any]]:
        """Return default medical insurance service item mapping."""
        return {
            "A001": {
                "name": "普通门诊诊查费",
                "category": "诊查费",
                "reimbursement": "甲类",
                "price": 10.0,
            },
            "A002": {
                "name": "专家门诊诊查费",
                "category": "诊查费",
                "reimbursement": "甲类",
                "price": 20.0,
            },
            "B001": {
                "name": "常规心电图",
                "category": "检查费",
                "reimbursement": "甲类",
                "price": 30.0,
            },
            "B002": {
                "name": "动态心电图",
                "category": "检查费",
                "reimbursement": "乙类",
                "price": 150.0,
            },
            "C001": {
                "name": "血常规检查",
                "category": "检验费",
                "reimbursement": "甲类",
                "price": 25.0,
            },
            "C002": {
                "name": "尿常规检查",
                "category": "检验费",
                "reimbursement": "甲类",
                "price": 20.0,
            },
            "C003": {
                "name": "肝功能检查",
                "category": "检验费",
                "reimbursement": "甲类",
                "price": 60.0,
            },
            "C004": {
                "name": "肾功能检查",
                "category": "检验费",
                "reimbursement": "甲类",
                "price": 50.0,
            },
            "C005": {
                "name": "血脂检查",
                "category": "检验费",
                "reimbursement": "乙类",
                "price": 80.0,
            },
            "C006": {
                "name": "血糖检查",
                "category": "检验费",
                "reimbursement": "甲类",
                "price": 15.0,
            },
        }

    def map_insurance_code(self, code: str) -> Optional[Dict[str, Any]]:
        """Map an insurance code to standardized information.

        Args:
            code: Insurance code (drug or service)

        Returns:
            Dictionary with name, category, reimbursement, etc., or None if not found
        """
        # Check drug mapping
        code_lower = code.lower()
        if code_lower in self._drug_mapping:
            result = self._drug_mapping[code_lower].copy()
            result['code'] = code
            result['type'] = 'drug'
            return result

        # Check service mapping
        if code in self._service_mapping:
            result = self._service_mapping[code].copy()
            result['code'] = code
            result['type'] = 'service'
            return result

        # Fuzzy search in keywords
        for drug_code, info in self._drug_mapping.items():
            if any(code_lower in kw.lower() for kw in info.get('keywords', [])):
                result = info.copy()
                result['matched_code'] = drug_code
                result['code'] = code
                result['type'] = 'drug'
                result['match_type'] = 'keyword'
                return result

        return None

    def get_reimbursement_category(self, code: str) -> Optional[str]:
        """Get reimbursement category (甲类/乙类/丙类) for a code."""
        info = self.map_insurance_code(code)
        return info.get('reimbursement') if info else None

    def is_reimbursable(self, code: str) -> bool:
        """Check if a code is reimbursable (not 丙类)."""
        cat = self.get_reimbursement_category(code)
        return cat in ('甲类', '乙类') if cat else False

    def find_drug_by_name(self, name: str) -> List[Dict[str, Any]]:
        """Find drugs by name search."""
        name_lower = name.lower()
        results = []
        for drug_code, info in self._drug_mapping.items():
            if name_lower in drug_code or name_lower in info.get('name', '').lower():
                result = info.copy()
                result['code'] = drug_code
                results.append(result)
            elif any(name_lower in kw.lower() for kw in info.get('keywords', [])):
                result = info.copy()
                result['code'] = drug_code
                results.append(result)
        return results

    def get_drug_reimbursement_ratio(self, code: str) -> Optional[float]:
        """Get reimbursement ratio for a drug code.

        Returns:
            Reimbursement ratio (0.0-1.0) or None if not found
        """
        cat = self.get_reimbursement_category(code)
        if cat == '甲类':
            return 1.0
        elif cat == '乙类':
            return 0.8  # Typically 80% reimbursed
        return None