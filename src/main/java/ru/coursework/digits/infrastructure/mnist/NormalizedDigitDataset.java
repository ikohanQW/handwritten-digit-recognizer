package ru.coursework.digits.infrastructure.mnist;

import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.port.DigitDatasetPort;
import ru.coursework.digits.infrastructure.image.StandardImagePreprocessor;

public final class NormalizedDigitDataset implements DigitDatasetPort {
    private final DigitDatasetPort source;
    private final StandardImagePreprocessor preprocessor = new StandardImagePreprocessor();

    public NormalizedDigitDataset(DigitDatasetPort source) {
        this.source = source;
    }

    @Override
    public int size() {
        return source.size();
    }

    @Override
    public DigitSample get(int index) {
        DigitSample sample = source.get(index);

        return new DigitSample(preprocessor.normalize(sample.pixels()), sample.label());
    }
}
