#!/bin/sh

# Exit immediately if a command exits with a non-zero status.
set -e

# Clear Laravel's configuration cache.
php artisan config:clear

# Execute the original command passed to the container.
exec "$@"