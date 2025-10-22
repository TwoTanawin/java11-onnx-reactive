package org.example.service;

import ai.onnxruntime.*;
import reactor.core.publisher.Mono;

import java.nio.FloatBuffer;
import java.util.Collections;

public class ReactiveOnnxService {

    private final OrtEnvironment env;
    private final OrtSession session;

    public ReactiveOnnxService(String modelPath) throws OrtException {
        this.env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        this.session = env.createSession(modelPath, options);
    }

    public Mono<Float> predict(float[] latestSequence) {
        return Mono.fromCallable(() -> {
            String inputName = session.getInputNames().iterator().next();
            long[] shape = new long[]{1, latestSequence.length};

            try (OnnxTensor inputTensor =
                         OnnxTensor.createTensor(env, FloatBuffer.wrap(latestSequence), shape)) {
                try (OrtSession.Result result =
                             session.run(Collections.singletonMap(inputName, inputTensor))) {
                    OnnxValue outputValue = result.get(0);
                    float[][] outputArray = (float[][]) outputValue.getValue();
                    return outputArray[0][0];
                }
            }
        });
    }

    public void close() throws OrtException {
        session.close();
        env.close();
    }
}