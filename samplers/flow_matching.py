class FlowMatchingSampler:
    @staticmethod
    def forward(target, time, noise):
        time = time.float().view(-1, 1)
        return (1 - time) * noise + time * target

    @staticmethod
    def reverse(series, velocity, dt):
        return series + velocity * dt
