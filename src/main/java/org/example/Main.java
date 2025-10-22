package org.example;

import ai.onnxruntime.*;

import org.example.service.ReactiveOnnxService;
import reactor.core.publisher.Mono;

public class Main {
    public static void main(String[] args) {
        try {
            String modelPath = "E:/Two/Machine-Learning/rust-inf/py/src/models/signal_predictor.onnx";
            ReactiveOnnxService service = new ReactiveOnnxService(modelPath);

            int length = 20;
            float[] latestSequence = new float[length];
            for (int i = 0; i < length; i++) {
                latestSequence[i] = (float) Math.sin(i * 0.1);
            }

            // Reactive prediction
            Mono<Float> predictionMono = service.predict(latestSequence);

            predictionMono.subscribe(
                    prediction -> System.out.println("Next predicted signal value (ONNX): " + prediction),
                    error -> System.err.println("Error: " + error.getMessage()),
                    () -> System.out.println("Prediction completed")
            );

            // Keep JVM alive for async execution
            Thread.sleep(1000);

            service.close();

        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}