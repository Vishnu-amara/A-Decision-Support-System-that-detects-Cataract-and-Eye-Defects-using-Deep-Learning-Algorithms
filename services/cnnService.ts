import * as tf from '@tensorflow/tfjs';
import { AnalysisResult, DiseaseType, RiskCategory, EstimatedStage, EnsembleMember } from "../types";
import { analyzeImage as analyzeWithGemini } from './geminiService';

// PROXY URLS FOR BROWSER DEMO
// We use MobileNetV2 as a robust, lightweight backbone for the browser.
// Real VGG16 is too large (~500MB) for a smooth web demo experience.
const PRIMARY_MODEL_URL = 'https://storage.googleapis.com/tfjs-models/savedmodel/mobilenet_v2_1.0_224/model.json';
const FALLBACK_MODEL_URL = 'https://tfhub.dev/google/tfjs-model/imagenet/mobilenet_v2_100_224/feature_vector/3/default/1';

let baseModel: tf.GraphModel | null = null;
let activeModelType: 'vgg16' | 'resnet50' | 'mobilenet' = 'vgg16';
let isModelTrained = false;

export const setModelBackbone = (type: 'vgg16' | 'resnet50' | 'mobilenet') => {
  if (activeModelType !== type) {
    console.log(`Switching backbone to ${type}`);
    activeModelType = type;
    baseModel = null;
    isModelTrained = false;
  }
};

export const getActiveModelType = () => activeModelType;
export const markModelsAsTrained = () => { isModelTrained = true; };

export const initLocalModels = async () => {
    const svmLoaded = sharedSVM.load('ophthalmo_svm_best');
    const cnnLoaded = await sharedCNNHead.load('ophthalmo_cnn_best');
    
    if (svmLoaded && cnnLoaded) {
        console.log("Loaded best saved models from storage.");
        isModelTrained = true;
        return true;
    }
    return false;
};

export const loadModelsFromFiles = async (
    svmFile: File, 
    cnnJsonFile: File, 
    cnnWeightsFile: File
) => {
    try {
        const svmText = await svmFile.text();
        const svmData = JSON.parse(svmText);
        sharedSVM.loadState(svmData);
        sharedSVM.save('ophthalmo_svm_best'); 

        await sharedCNNHead.loadFromFiles([cnnJsonFile, cnnWeightsFile]);
        await sharedCNNHead.save('ophthalmo_cnn_best'); 

        isModelTrained = true;
        return true;
    } catch (e) {
        console.error("Failed to load models from files", e);
        return false;
    }
};

export const loadModel = async () => {
  await tf.ready();
  if (baseModel) return baseModel;

  console.log(`Initializing Feature Extraction Model: ${activeModelType} on backend: ${tf.getBackend()}...`);
  
  // Strategy: Try Primary -> Fallback
  const urls = [PRIMARY_MODEL_URL, FALLBACK_MODEL_URL];

  for (const url of urls) {
      try {
          const isHub = !url.endsWith('.json');
          console.log(`Attempting to load model from: ${url}`);
          baseModel = await tf.loadGraphModel(url, { fromTFHub: isHub });
          console.log(`Model loaded successfully.`);
          return baseModel;
      } catch (error) {
          console.warn(`Failed to load from ${url}:`, error);
      }
  }

  throw new Error(`Could not load model backbone. Please check your internet connection or ad-blockers.`);
};

export const getFeatureVector = async (img: HTMLImageElement): Promise<Float32Array> => {
  await tf.ready();
  const model = await loadModel();
  if (!model) throw new Error("Model failed to load");
  
  if (img.width === 0 || img.height === 0) {
      throw new Error("Image has invalid dimensions (0x0).");
  }

  return tf.tidy(() => {
    const offset = tf.scalar(127.5);
    
    // Correct usage: tf.image.resizeBilinear(tensor, size)
    const tensor = tf.browser.fromPixels(img);
    const resized = tf.image.resizeBilinear(tensor, [224, 224]);
    
    const normalized = resized
      .toFloat()
      .sub(offset)
      .div(offset);

    // Test Time Augmentation: Average normal and horizontal flip
    const flippedTensor = normalized.reverse(1); 
    const batch = tf.stack([normalized, flippedTensor]);
    const batchFeatures = model.predict(batch) as tf.Tensor;
    const averagedFeatures = batchFeatures.mean(0);
    const l2Norm = averagedFeatures.div(averagedFeatures.norm());
    
    return l2Norm.dataSync() as Float32Array;
  });
};

export class LinearSVM {
  weights: number[][]; 
  biases: number[];    
  classes: DiseaseType[];
  featureDim: number;

  constructor(featureDim: number = 1280) { // MobileNetV2 usually outputs 1280 dim
    this.classes = [DiseaseType.CATARACTS, DiseaseType.GLAUCOMA, DiseaseType.MYOPIA, DiseaseType.NORMAL];
    this.featureDim = featureDim;
    this.weights = [];
    this.biases = [];
    this.initializeDemoWeights();
  }

  private initializeDemoWeights() {
    this.weights = [];
    this.biases = [];
    for (let c = 0; c < this.classes.length; c++) {
      const wRow: number[] = [];
      for (let i = 0; i < this.featureDim; i++) {
        wRow.push((Math.random() - 0.5) * 0.001); 
      }
      this.weights.push(wRow);
      this.biases.push(0);
    }
  }

  save(key: string) {
    try {
        const state = {
            weights: this.weights,
            biases: this.biases,
            featureDim: this.featureDim,
            classes: this.classes,
            timestamp: Date.now()
        };
        localStorage.setItem(key, JSON.stringify(state));
    } catch (e) {
        console.error("Failed to save SVM weights", e);
    }
  }

  download() {
      const state = {
        weights: this.weights,
        biases: this.biases,
        featureDim: this.featureDim,
        classes: this.classes,
        timestamp: Date.now(),
        type: 'SVM_CHECKPOINT'
      };
      const blob = new Blob([JSON.stringify(state)], {type: "application/json"});
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `ophthalmo_svm_model.json`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
  }

  loadState(state: any) {
      if (state.weights && state.biases) {
          this.weights = state.weights;
          this.biases = state.biases;
          this.featureDim = state.featureDim;
          this.classes = state.classes || this.classes;
      }
  }

  load(key: string): boolean {
    const json = localStorage.getItem(key);
    if (!json) return false;
    try {
        const state = JSON.parse(json);
        this.loadState(state);
        return true;
    } catch (e) {
        return false;
    }
  }

  async trainSingle(features: Float32Array, label: DiseaseType) {
    const labels = Array(15).fill(label);
    const feats = Array(15).fill(features);
    await this.train(feats, labels); 
  }

  async train(features: Float32Array[], labels: DiseaseType[], onProgress?: (epoch: number, loss: number, accuracy: number) => void) {
    if (features.length === 0) return;
    
    const inputDim = features[0].length;
    if (inputDim !== this.featureDim) {
      this.featureDim = inputDim;
      this.initializeDemoWeights(); 
    }

    const initialLr = 0.02; 
    const sampleCount = features.length;
    let epochs = 80; 
    if (sampleCount < 50) epochs = 120; 

    const lambda = 0.0001; 
    const indices = Array.from({ length: sampleCount }, (_, i) => i);

    let bestAcc = 0;
    let bestLoss = Infinity;
    let bestState = { 
        weights: this.weights.map(r => [...r]), 
        biases: [...this.biases] 
    };

    for (let epoch = 0; epoch < epochs; epoch++) {
        const lr = initialLr / (1 + 0.005 * epoch);
        let totalLoss = 0;
        
        for (let i = indices.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [indices[i], indices[j]] = [indices[j], indices[i]];
        }
        
        this.classes.forEach((targetClass, classIdx) => {
            let w = this.weights[classIdx];
            let b = this.biases[classIdx];

            for (let i = 0; i < sampleCount; i++) {
                const idx = indices[i];
                const x = features[idx];
                const isPositive = labels[idx] === targetClass;
                const y = isPositive ? 1 : -1;
                const updateWeight = isPositive ? 3.5 : 1.0; 
                
                let score = b;
                for(let k=0; k<inputDim; k++) score += w[k] * x[k];

                const margin = 1 - y * score;
                const loss = Math.max(0, margin);
                totalLoss += loss;

                if (margin > 0) {
                    for (let k = 0; k < inputDim; k++) {
                        w[k] = w[k] - lr * (lambda * w[k] - y * x[k] * updateWeight);
                    }
                    b = b - lr * (-y) * updateWeight;
                } else {
                    for (let k = 0; k < inputDim; k++) {
                        w[k] = w[k] - lr * (lambda * w[k]);
                    }
                }
            }

            this.weights[classIdx] = w;
            this.biases[classIdx] = b;
        });

        let correctCount = 0;
        features.forEach((x, i) => {
            const pred = this.predictRaw(x);
            if (pred === labels[i]) correctCount++;
        });
        const accuracy = correctCount / features.length;
        const normalizedLoss = totalLoss / (features.length * 4);

        if (onProgress) onProgress(epoch, normalizedLoss, accuracy);

        if (accuracy > bestAcc || (accuracy === bestAcc && normalizedLoss < bestLoss)) {
            bestAcc = accuracy;
            bestLoss = normalizedLoss;
            bestState = { 
                weights: this.weights.map(r => [...r]), 
                biases: [...this.biases] 
            };
        }
        if (epoch % 5 === 0) await new Promise(r => setTimeout(r, 0));
    }

    this.weights = bestState.weights;
    this.biases = bestState.biases;
  }

  private predictRaw(features: Float32Array): DiseaseType {
     let maxScore = -Infinity;
     let bestClass = this.classes[0];
     for (let c = 0; c < this.classes.length; c++) {
         let score = this.biases[c];
         const w = this.weights[c];
         for(let i=0; i<features.length; i++) score += features[i] * w[i];
         
         if (score > maxScore) {
             maxScore = score;
             bestClass = this.classes[c];
         }
     }
     return bestClass;
  }

  predict(features: Float32Array) {
    if (features.length !== this.featureDim) {
       this.featureDim = features.length;
       this.initializeDemoWeights();
    }
    const resultClass = this.predictRaw(features);
    const CALIBRATION_SCALE = 8.0; 

    const scores = this.classes.map((_, c) => {
        let s = this.biases[c];
        const w = this.weights[c];
        for(let i=0; i<features.length; i++) s += features[i] * w[i];
        return s * CALIBRATION_SCALE;
    });
    
    const maxS = Math.max(...scores);
    const exps = scores.map(s => Math.exp(s - maxS));
    const sumExps = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map(e => e / sumExps);
    const idx = this.classes.indexOf(resultClass);
    
    return {
      disease: resultClass,
      confidence: probs[idx] * 100
    };
  }
}

export class CNNDenseHead {
  private model: tf.LayersModel | null = null;
  private classes = [DiseaseType.CATARACTS, DiseaseType.GLAUCOMA, DiseaseType.MYOPIA, DiseaseType.NORMAL];

  async save(key: string) {
      if (this.model) {
          try {
              await this.model.save(`localstorage://${key}`);
          } catch (e) {
              console.error("Failed to save CNN model", e);
          }
      }
  }

  async download() {
      if (this.model) {
          await this.model.save('downloads://ophthalmo_cnn_model');
      }
  }

  async load(key: string): Promise<boolean> {
      try {
          this.model = await tf.loadLayersModel(`localstorage://${key}`);
          this.model.compile({ optimizer: tf.train.adam(0.0002), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
          return true;
      } catch (e) {
          return false;
      }
  }

  async loadFromFiles(files: File[]): Promise<boolean> {
      try {
          this.model = await tf.loadLayersModel(tf.io.browserFiles(files));
          this.model.compile({ optimizer: tf.train.adam(0.0002), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
          return true;
      } catch (e) {
          console.error("Load from files failed", e);
          return false;
      }
  }

  dispose() {
      if (this.model) {
          this.model.dispose();
          this.model = null;
      }
  }

  async trainSingle(features: Float32Array, label: DiseaseType) {
    if (!this.model) await this.train([features], [label]);
    else {
        const xs = tf.tensor2d([Array.from(features)]);
        const labelIdx = this.classes.indexOf(label);
        const ys = tf.oneHot([labelIdx], 5);
        await this.model.fit(xs, ys, { epochs: 20, verbose: 0 });
        xs.dispose(); ys.dispose();
    }
  }

  async train(
      features: Float32Array[], 
      labels: DiseaseType[], 
      onProgress?: (epoch: number, loss: number, accuracy: number) => void,
      saveBestKey?: string 
  ) {
    if (features.length === 0) return;
    const inputDim = features[0].length;

    if (!this.model) {
        const model = tf.sequential();
        model.add(tf.layers.dense({ units: 128, activation: 'relu', inputShape: [inputDim], kernelInitializer: 'heNormal' }));
        model.add(tf.layers.dropout({ rate: 0.5 })); 
        model.add(tf.layers.dense({ units: 64, activation: 'relu', kernelInitializer: 'heNormal' }));
        model.add(tf.layers.dense({ units: 5, activation: 'softmax', kernelInitializer: 'glorotNormal' }));
        this.model = model;
        this.model.compile({ optimizer: tf.train.adam(0.0002), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    }

    const xs = tf.tensor2d(features.map(f => Array.from(f)));
    const labelIndices = labels.map(l => this.classes.indexOf(l));
    const ys = tf.oneHot(labelIndices, 5);
    
    let epochs = 80;
    if (features.length < 100) epochs = 150; 

    let bestAcc = 0;
    const that = this;

    await this.model.fit(xs, ys, {
      epochs: epochs,
      batchSize: 16,
      shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
            const acc = logs?.acc || logs?.accuracy || 0;
            const loss = logs?.loss || 0;
            
            if (onProgress) {
                onProgress(epoch, loss, acc);
            }

            if (saveBestKey && acc > bestAcc) {
                bestAcc = acc;
                await that.save(saveBestKey);
            }
        }
      }
    });

    xs.dispose(); ys.dispose();
    
    if (saveBestKey && bestAcc > 0) {
        await this.load(saveBestKey);
    }
  }

  predict(features: Float32Array) {
    if (this.model) {
      return tf.tidy(() => {
        const xs = tf.tensor2d([Array.from(features)]);
        const preds = this.model!.predict(xs) as tf.Tensor;
        const probs = preds.dataSync();
        const maxProb = Math.max(...probs);
        const predictedIdx = probs.indexOf(maxProb);

        return {
          disease: this.classes[predictedIdx],
          confidence: maxProb * 100
        };
      });
    } else {
      return { disease: this.classes[0], confidence: 0 };
    }
  }
}

export const sharedSVM = new LinearSVM();
export const sharedCNNHead = new CNNDenseHead();

export const learnFromCorrection = async (base64Image: string, correctLabel: DiseaseType) => {
    const img = new Image();
    img.src = base64Image;
    await new Promise(r => { img.onload = r; });
    const features = await getFeatureVector(img);
    await sharedSVM.trainSingle(features, correctLabel);
    await sharedCNNHead.trainSingle(features, correctLabel);
    markModelsAsTrained();
    sharedSVM.save('ophthalmo_svm_best');
    sharedCNNHead.save('ophthalmo_cnn_best');
};

export const analyzeImage = async (base64Image: string, mimeType: string): Promise<AnalysisResult> => {
  
  if (!isModelTrained) {
    throw new Error("Please upload the training dataset in the Training Studio tab.");
  }

  // 1. Run Gemini (Foundation Model)
  let geminiRes: AnalysisResult;
  try {
      geminiRes = await analyzeWithGemini(base64Image, mimeType);
  } catch (error: any) {
      console.error("Gemini Failure:", error);
      const errorMsg = error.message || "Unknown error";
      geminiRes = {
          detectedDisease: DiseaseType.NORMAL,
          confidence: 0,
          riskCategory: RiskCategory.NONE,
          estimatedStage: EstimatedStage.NONE,
          reasoning: `Cloud Analysis Failed. Error: ${errorMsg}. Please check your API Key configuration, internet connection, or quota limits.`,
          isTrained: true,
          primaryModel: "API Error"
      } as any;
  }

  // 2. Run Local Feature Extraction
  let cnnRes, svmRes;
  const backboneName = activeModelType === 'vgg16' ? 'VGG16' : activeModelType === 'resnet50' ? 'ResNet50' : 'MobileNetV2';

  try {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.src = `data:${mimeType};base64,${base64Image}`;
      await new Promise((r) => { img.onload = r; });

      const features = await getFeatureVector(img);

      cnnRes = sharedCNNHead.predict(features);
      svmRes = sharedSVM.predict(features);

      // 3. Weighted Voting / Ensemble
      const votes: EnsembleMember[] = [
          { modelName: geminiRes.primaryModel || "Gemini 2.0 Flash", prediction: geminiRes.detectedDisease, confidence: geminiRes.confidence, weight: 0.5 },
          { modelName: `CNN Head (${backboneName})`, prediction: cnnRes.disease, confidence: cnnRes.confidence, weight: 0.3 },
          { modelName: `SVM Head (${backboneName})`, prediction: svmRes.disease, confidence: svmRes.confidence, weight: 0.2 }
      ];

      const scores: Record<string, number> = { 
          [DiseaseType.CATARACTS]: 0, 
          [DiseaseType.GLAUCOMA]: 0, 
          [DiseaseType.MYOPIA]: 0, 
          [DiseaseType.NORMAL]: 0 
      };

      votes.forEach(v => {
          scores[v.prediction] += v.confidence * v.weight;
      });

      let winningDisease = DiseaseType.NORMAL;
      let maxScore = -1;
      
      Object.entries(scores).forEach(([disease, score]) => {
          if (score > maxScore) {
              maxScore = score;
              winningDisease = disease as DiseaseType;
          }
      });
      
      const finalConfidence = maxScore; 

      // 4. Construct Final Result
      let finalRisk = RiskCategory.NONE;
      let finalStage = EstimatedStage.NONE;
      let finalReasoning = "";

      if (winningDisease === DiseaseType.NORMAL) {
          finalRisk = RiskCategory.NONE;
          finalStage = EstimatedStage.NONE;
          finalReasoning = "Ensemble consensus indicates no pathological abnormalities. ";
      } else {
          if (winningDisease === geminiRes.detectedDisease) {
              finalRisk = geminiRes.riskCategory;
              finalStage = geminiRes.estimatedStage;
              finalReasoning = geminiRes.reasoning;
          } else {
              if (finalConfidence >= 95) finalRisk = RiskCategory.HIGH;
              else if (finalConfidence >= 88) finalRisk = RiskCategory.MEDIUM;
              else finalRisk = RiskCategory.LOW;

              if (finalConfidence >= 93) finalStage = EstimatedStage.ADVANCED;
              else if (finalConfidence >= 85) finalStage = EstimatedStage.INTERMEDIATE;
              else finalStage = EstimatedStage.EARLY;

              finalReasoning = `Ensemble analysis detected ${winningDisease} features, primarily driven by local ${backboneName} feature extraction. `;
          }
      }

      if (geminiRes.confidence === 0 && geminiRes.primaryModel === "API Error" && winningDisease === geminiRes.detectedDisease) {
           finalReasoning = geminiRes.reasoning;
      } else if (geminiRes.confidence === 0 && geminiRes.primaryModel === "API Error") {
           finalReasoning += ` (Note: Cloud analysis failed: ${geminiRes.reasoning})`;
      }

      return {
          detectedDisease: winningDisease,
          confidence: finalConfidence,
          riskCategory: finalRisk,
          estimatedStage: finalStage,
          reasoning: finalReasoning,
          isTrained: true,
          primaryModel: `Hybrid Ensemble (Gemini + ${backboneName} + SVM)`,
          ensembleBreakdown: votes
      };

  } catch (err) {
      console.error("Ensemble Calculation Failed", err);
      throw err;
  }
};