// Neural network parameters

let W1, b1, W2, b2;


// Load pretrained weights and biases

async function loadModel() {

    const response = await fetch("weights.json");

    if (!response.ok) {
        throw new Error("Unable to load model weights");
    }

    const model = await response.json();

    W1 = model.W1;
    b1 = model.b1;
    W2 = model.W2;
    b2 = model.b2;

    console.log("Model loaded successfully");
}


// Sigmoid activation function

function sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
}


// Softmax activation function

function softmax(z) {

    const max = Math.max(...z);

    const exp = z.map(value => Math.exp(value - max));

    const sum = exp.reduce((a, b) => a + b, 0);

    return exp.map(value => value / sum);
}


// Matrix-vector multiplication

function matvec(W, x) {

    return W.map(row =>
        row.reduce((sum, weight, i) =>
            sum + weight * x[i], 0)
    );
}


// Forward propagation

function forward(x) {

    // Hidden layer pre-activation
    const z1 = matvec(W1, x).map(
        (value, i) => value + b1[i]
    );

    // Hidden layer activation
    const a1 = z1.map(sigmoid);

    // Output layer pre-activation
    const z2 = matvec(W2, a1).map(
        (value, i) => value + b2[i]
    );

    // Output probabilities
    const a2 = softmax(z2);

    return { a1, a2 };
}


// Identify predicted digit

function classify(x) {

    const { a1, a2 } = forward(x);

    const confidence = Math.max(...a2);

    const digit = a2.indexOf(confidence);

    return {
        digit,
        confidence,
        probabilities: a2,
        hiddenActivations: a1
    };
}
