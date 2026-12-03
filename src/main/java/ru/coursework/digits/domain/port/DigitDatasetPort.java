package ru.coursework.digits.domain.port;

import ru.coursework.digits.domain.model.DigitSample;

public interface DigitDatasetPort {
    int size();

    DigitSample get(int index);
}
