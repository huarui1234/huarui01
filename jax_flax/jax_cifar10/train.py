import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
import tensorflow_datasets as tfds
import tensorflow as tf
class CNN(nn.Module):
    @nn.compact
    #卷积层1 +池化
    def __call__(self, x):
        x = nn.Conv(features=32, kernel_size=(3, 3))(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))

        #卷积层2 +池化
        x = nn.Conv(features=64, kernel_size=(3, 3))(x)
        x = nn.relu(x)
        x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))

        #全连接层
        x = x.reshape((x.shape[0], -1))  #展平为一维
        x = nn.Dense(features=128)(x)
        x = nn.relu(x)
        x = nn.Dense(features=10)(x)#10类分类输出
        return x
from flax.training import train_state

def create_train_state(rng, learning_rate):
    model = CNN()
    #初始化模型参数（用随机输入触发形状推断）
    params = model.init(rng, jnp.ones((1, 32, 32, 3)))
    #选择优化器（Adam）
    tx = optax.adam(learning_rate)
    return train_state.TrainState.create(
        apply_fn=model.apply, 
        params=params, 
        tx=tx
    )
def cross_entropy_loss(logits, labels):
    return optax.softmax_cross_entropy_with_integer_labels(
        logits=logits, labels=labels
        ).mean()

def compute_accuracy(logits, labels):
    predictions = jnp.argmax(logits, axis=1)
    return jnp.mean(predictions == labels)
@jax.jit
def train_step(state, batch):
    def loss_fn(params):
        logits = state.apply_fn(params, batch['images'])
        loss = cross_entropy_loss(logits, batch['label'])
        return loss, logits

    (loss, logits), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    accuracy = compute_accuracy(logits, batch['label'])
    state = state.apply_gradients(grads=grads)
    return state, loss, accuracy

@jax.jit
def eval_step(params, batch):
    logits = CNN().apply(params, batch['images'])
    accuracy = compute_accuracy(logits, batch['label'])
    return accuracy

def load_cifar10():
    train_ds, test_ds = tfds.load(
        'cifar10',
        split=['train', 'test'],
        as_supervised=True,
        batch_size=-1
    )

    train_images, train_labels = tfds.as_numpy(train_ds)
    test_images, test_labels = tfds.as_numpy(test_ds)

    train_images = train_images.astype(jnp.float32) / 255.0
    test_images = test_images.astype(jnp.float32) / 255.0
    train_labels = train_labels.astype(jnp.int32)
    test_labels = test_labels.astype(jnp.int32)

    def batch_dataset(images, labels, batch_size):
        num_batches = len(images) // batch_size
        for i in range(num_batches):
            start = i * batch_size
            end = start + batch_size
            yield {'images': images[start:end], 'label': labels[start:end]}

    batch_size = 128
    train_batches = list(batch_dataset(train_images, train_labels, batch_size))
    test_batches = list(batch_dataset(test_images, test_labels, batch_size))

    return train_batches, test_batches
        
def main():
    #超函数
    learning_rate = 0.001
    num_epochs = 10
    rng = jax.random.PRNGKey(0)

    #加载数据
    train_batches, test_batches = load_cifar10()
    print(f"训练集批次数: {len(train_batches)}, 测试集批次数: {len(test_batches)}")

    state = create_train_state(rng, learning_rate)

    for epoch in range(num_epochs):
        train_loss = 0.0
        train_accuracy = 0.0
        for batch in train_batches:
            state, loss, accuracy = train_step(state, batch)
            train_loss += loss
            train_accuracy += accuracy
        train_loss /= len(train_batches)
        train_accuracy /= len(train_batches)

        test_accuracy = 0.0
        for batch in test_batches:
            accuracy = eval_step(state.params, batch)
            test_accuracy += accuracy
        test_accuracy /= len(test_batches)

        print(f"Epoch {epoch + 1}/{num_epochs}, "
                f"Train Loss: {train_loss:.4f}, "
                f"Train Acc: {train_accuracy:.4f}, "
                f"Test Acc: {test_accuracy:.4f}")
        
        if test_accuracy >= 0.5:
            print(f"精度达标({test_accuracy:.4f}≥0.5)，训练完成！")
            break

if __name__ == "__main__":
    main()