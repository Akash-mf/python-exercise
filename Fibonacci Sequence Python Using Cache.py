cache = {}  # Cache to store previously computed Fibonacci numbers

def fibonacci(n):
	if n <= 1:
		return n
	elif n in cache:
		return cache[n]
	else:
		result = fibonacci(n-1) + fibonacci(n-2)
		cache[n] = result  # Store the result in cache for future use
		return result

n = int(input())
for i in range(0, n):
	print(fibonacci(i), end=' ')