package ru.coursework.digits.application;

import ru.coursework.digits.domain.model.NetworkInspection;
import ru.coursework.digits.domain.model.Prediction;
import ru.coursework.digits.domain.port.ImagePreprocessorPort;
import ru.coursework.digits.domain.port.NeuralNetworkPort;

import java.awt.image.BufferedImage;

public final class RecognitionUseCase {
    private final ImagePreprocessorPort preprocessor;
    private final NeuralNetworkPort network;

    public RecognitionUseCase(ImagePreprocessorPort preprocessor, NeuralNetworkPort network) {
        this.preprocessor = preprocessor;
        this.network = network;
    }

    public RecognitionResult execute(BufferedImage image) {
        if (image == null) {
            throw new IllegalArgumentException("Сначала нарисуйте цифру или загрузите изображение");
        }
        double[] pixels = preprocessor.preprocess(image);
        double ink = 0.0;

        for (double pixel : pixels) {
            ink += pixel;
        }

        if (ink < 4.0) {
            throw new IllegalArgumentException("На изображении не обнаружена цифра");
        }

        Prediction prediction = network.predict(pixels);
        NetworkInspection inspection = network.inspect(pixels);
        BufferedImage preview = preprocessor.createPreview(pixels, 6);

        return new RecognitionResult(prediction, inspection, pixels, preview);
    }

    public record RecognitionResult(
            Prediction prediction,
            NetworkInspection inspection,
            double[] normalizedPixels,
            BufferedImage preview
    ) {
        @Override
        public double[] normalizedPixels() {
            return normalizedPixels.clone();
        }
    }
}
