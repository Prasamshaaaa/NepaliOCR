# NepaliOCR — Literature Review

## 1. Introduction
## 2. Existing Nepali OCR Research

### Paper 1: Optical Text Recognition in Nepali and Bengali: A Transformer-based Approach (2023)

**Authors:** S. M. Rakib Hasan, Aakar Dhakal, Md Humaion Kabir Mehedi, Annajiat Alim Rasel

**Publication:** 2023 IEEE Fifth International Conference on Advances in Electronics, Computers and Communications (ICAECC)

**DOI:** 10.1109/ICAECC59324.2023.10560081

**1. Research Objective**

The research aims to develop an image-based OCR system for recognizing Bengali and Nepali text using deep learning and Transformer architectures.

**2. Methodology**

- Uses Microsoft TrOCR as the base architecture.
- Employs an encoder-decoder Transformer model.
- Investigates printed and handwritten text images.
- Discusses text segmentation and feature extraction.

**3. Key Findings**

- The authors report promising recognition performance for Bengali and Nepali.
- The study demonstrates the potential of Transformer-based architectures for low-resource language OCR.

**4. Identified Limitations and Research Questions**

- Dataset size and composition need further investigation.
- Separate performance for printed and handwritten Nepali needs verification.
- Recognition performance on degraded and historical documents is unclear.
- Generalization across different handwriting styles and fonts needs investigation.
- Detailed experimental results and evaluation metrics require access to the full paper.

**5. Relevance to NepaliOCR**

This research provides an important reference for Transformer-based Nepali OCR. NepaliOCR will investigate a broader recognition framework covering printed, handwritten, and degraded Nepali documents, with emphasis on generalization across different document types.

**6. Source**

https://doi.org/10.1109/ICAECC59324.2023.10560081

### Paper 2: Assessing and Analyzing Tesseract Based Nepali Script OCR (2019)

**Authors:** Sudan Prajapati, Aman Maharjan, Shashidhar Ram Joshi, Bikash Balami

**Publication:** Deerwalk Journal of Computer Science and Information Technology, Volume 1, pages 37–46, March 2019.

**Research Objective:**

To evaluate the performance of the Tesseract OCR engine for printed Nepali character recognition.

**Dataset:**
- 69 different Nepali fonts.
- 2,484 consonant samples reported in the abstract.
- 2,520 individual characters reported in the experimental section.
- Characters were printed and scanned at 300 DPI.

**Methodology:**
1. Image acquisition from printed Nepali characters.
2. Median filtering for noise removal.
3. Character segmentation and preprocessing.
4. Feature extraction using character outlines and geometric features.
5. Classification using the Tesseract OCR engine.

**Experimental Results:**

| Metric | Result |
|---|---:|
| Training accuracy | 96% |
| Testing accuracy | 69% |
| Training time | 2.1 minutes |
| Testing time | 30 seconds |
| Training/testing split | 80% / 20% |

The experiments were repeated ten times using random samples.

**Key Findings:**
- Tesseract achieved 96% training accuracy and 69% testing accuracy.
- The authors identified overfitting as a major issue.
- Character segmentation is challenging because of Nepali modifiers, compound characters, and variations in character size.
- The authors highlight handwritten Devanagari recognition as a possible direction for future research.

**Limitations:**
- Focuses on printed consonant recognition.
- Does not evaluate complete document-level OCR.
- Does not investigate handwritten Nepali recognition.
- Does not evaluate degraded historical documents.
- The difference between training and testing accuracy indicates limited generalization in the reported experiment.

**Relevance to NepaliOCR:**

This paper provides a traditional OCR baseline and highlights the importance of segmentation and generalization. NepaliOCR will investigate modern deep-learning approaches for printed, handwritten, and degraded Nepali documents.

**Source:** Prajapati et al. (2019), DOI/link not identified in the paper.

https://journal.deerwalk.edu.np/pdf/assessing-and-analyzing-tesseract-based-nepali-script-ocr.pdf


### Paper 3: Deep Learning Approach for Offline Nepali Handwritten Word Recognition (2025)

**Authors:** Regent Nanda Vaidya and Bal Krishna Bal

**Publication:** AIST 2024, Communications in Computer and Information Science, Volume 2364, pages 138–150. First published online July 3, 2025.

**DOI:** 10.1007/978-3-031-97019-1_11

**1. Research Objective**

To develop a deep-learning-based approach for offline handwritten Nepali word recognition, addressing challenges associated with complex Devanagari character structures and ligatures.

**2. Dataset**

- 8,558 handwritten Nepali word samples.
- Collected from 28 individuals.
- A Synthetic Nepali Fonts Dataset was also used for pretraining.

**3. Methodology**

- Uses Convolutional Recurrent Neural Networks (CRNN).
- Investigates attention-based encoder-decoder architectures.
- Pretrains models using synthetic Nepali font images.
- Fine-tunes models using real handwritten Nepali samples.
- Evaluates using accuracy and Character Error Rate (CER).

**4. Experimental Results**

- Reported recognition accuracy: 81%.
- Reported Character Error Rate (CER): 5%.
- Depth-wise separable convolutions and Squeeze-and-Excitation blocks reduced model parameters by 63%, with approximately a 2% accuracy reduction and a 1% CER increase.

**5. Limitations and Research Questions**

- The dataset contains handwriting from 28 individuals, so generalization to a wider population requires investigation.
- Writer-independent evaluation details need verification from the full paper.
- Recognition of complete documents and complex layouts is not established by the abstract.
- Printed and degraded document recognition are outside the main focus.
- Detailed preprocessing and experimental configurations require access to the full chapter.

**6. Relevance to NepaliOCR**

This research provides an important foundation for handwritten Nepali word recognition. Its use of synthetic pretraining followed by real-handwriting fine-tuning is particularly relevant. NepaliOCR will investigate how such approaches can be integrated into a broader framework for printed, handwritten, and degraded Nepali documents.

**7. Source**

https://doi.org/10.1007/978-3-031-97019-1_11


### Paper 4: Reading Nepali Handwriting with Machine-Drafted Labels: Full Fine-Tuning of a 720M-Parameter Recogniser (2026)

**Authors:** Arun Kumar Shrestha, Roman Kasichhwa, Richard Khewa Limbu

**Publication:** Ekamind Labs, 2026. Research manuscript.

**Source:** https://ekamind.com.np/research/nepali-ocr-model

**1. Research Objective**

To investigate whether a large pretrained OCR model can be fine-tuned for handwritten Nepali recognition using machine-generated transcriptions as training labels.

**2. Dataset**

- 8,558 photographed examination scripts.
- 195,192 training line crops.
- 5,150 validation crops.
- 5,146 test crops.
- Transcriptions generated using Gemini 2.5 Flash.
- Data collected from examination scripts written by students of one institution.

**3. Methodology**

- Uses the 720-million-parameter Surya OCR recognizer.
- Fine-tunes the full model using handwritten Nepali line images.
- Uses automatically generated labels, referred to as silver labels.
- Uses page-level separation for training, validation, and testing.
- Evaluates using Character Error Rate (CER) and Word Error Rate (WER).

**4. Experimental Results**

| Model | CER |
|---|---:|
| Tesseract | 90.6% |
| EasyOCR | 64.6% |
| Surya base model | 59.2% |
| Fine-tuned Surya | 20.0% |

Lower CER indicates better agreement with the reference transcription.

**5. Limitations**

- Evaluation labels are machine-generated and have not been fully verified by human transcribers.
- The dataset is not writer-independent because writer identities are not recorded.
- The dataset comes from one institution.
- The authors identify errors involving empty image crops and memorization of training labels.
- AI-assisted label adjudication is preliminary and does not replace human verification.
- The model is not suitable for high-stakes transcription without human review.

**6. Relevance to NepaliOCR**

This research demonstrates the potential of fine-tuning large pretrained OCR models for Nepali handwriting recognition. It also highlights the importance of verified ground-truth labels, writer-independent evaluation, and handling empty or uncertain image regions.

NepaliOCR will investigate reliable evaluation and generalization across different writers, document sources, and document types.

**7. Source**

https://ekamind.com.np/research/nepali-ocr-model

### Paper 5: Nepali OCR Benchmark Dataset (2026)

**Authors/Organization:** Ekamind Labs, in collaboration with Khwopa College of Engineering.

**Publication:** 2026 research report.

**Source:** https://ekamind.com.np/research/nepali-ocr-benchmark

**1. Research Objective**

To develop a writer-diverse Nepali handwritten OCR benchmark that can support reliable evaluation of handwriting recognition systems.

**2. Planned Dataset**

- Target of 1,000 writers.
- Target of 12,000 handwritten Nepali sentence samples.
- Each sentence is intended to be written by approximately 10–11 different individuals.
- Designed to capture variations in individual handwriting styles.

**3. Methodology and Evaluation Design**

- Collect handwritten Nepali sentences from multiple writers.
- Use repeated sentence content across different writers.
- Separate development and test sets by writer identity.
- Evaluate whether OCR systems can recognize handwriting from previously unseen individuals.

**4. Research Contribution**

The proposed dataset emphasizes writer-independent evaluation. This helps distinguish genuine handwriting recognition ability from performance gained by recognizing writing styles already encountered during training.

**5. Limitations and Current Status**

- The report describes a planned dataset rather than a completed benchmark.
- Scanning was still pending at the time of the report.
- Final dataset quality, annotation accuracy, availability, and benchmark results require verification.
- Its usefulness will depend on the completion and public release of the dataset.

**6. Relevance to NepaliOCR**

This research is highly relevant to NepaliOCR's evaluation strategy. It highlights the importance of writer diversity and writer-independent testing. We should consider similar evaluation principles when developing our own dataset and experiments.

**7. Source**

https://ekamind.com.np/research/nepali-ocr-benchmark

## 3. Printed Devanagari OCR
## 4. Handwritten Nepali Recognition
## 5. Degraded and Historical Documents
## 6. Deep Learning Architectures
## 7. Existing Datasets
## 8. Research Gaps
## 9. References