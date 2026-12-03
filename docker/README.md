## Push docker images into GitHub container repository

Here is the simplest way how to push the images into GitHub container repository.
The user has to have Maintainer/Owner rights of the organization.

```sh
GHCR_PAT=github_token_XXXX
echo $GHCR_PAT | docker login ghcr.io -u username --password-stdin
docker compose build
docker compose push
```

## Persistent storage

This project expects `storage.data_dir` in `config.yaml` to be mounted
inside the `gaiatesting` container.

The compose file defines a named volume `data` configured to bind a
host directory into the container. This keeps a named volume entry
while persisting data on the host. By default, it uses the
`./tests/data` directory on the host.

To use a different host directory, you can either run:

```
HOST_DATA_DIR=/data/gaia_tsf docker compose up
```

or create a `.env` file and run `docker compose up` to pick up
`HOST_DATA_DIR` from the file.

## Shared data directory for multiple users

Computations may be run by different host users while sharing a single
`HOST_DATA_DIR`. To keep all files writable by everyone involved, the
data directory is shared via a common Unix group (referred to as
`$GAIA_GROUP` below, e.g. `gaia-tsf`), using setgid directories and default
POSIX ACLs.

```sh
GAIA_GROUP=<group name>
```

### One-time setup (on the host, by an admin)

Add users to the group (re-login required to take effect):

```sh
sudo usermod -aG $GAIA_GROUP <username>
```

Prepare the data directory (`HOST_DATA_DIR`, e.g. `/data/gaia_tsf`):

```sh
DIR=/data/gaia_tsf
sudo chgrp -R $GAIA_GROUP $DIR
sudo chmod -R g+rwX $DIR
# new files/dirs inherit the group
sudo find $DIR -type d -exec chmod g+s {} +
# group rw on existing files and as default for newly created ones
sudo setfacl -R -m g:$GAIA_GROUP:rwX $DIR
sudo setfacl -R -d -m g:$GAIA_GROUP:rwX $DIR
```

With a default ACL in place the user's umask is not applied, so files
created inside the data directory get group write permission regardless
of the user's shell settings. The filesystem must support POSIX ACLs
(ext4, xfs; NFSv4 uses different ACL tools).

### Running computations

Run commands in the container under your own UID and the shared group:

```sh
GAIA_GROUP=<group name> ; docker exec -it -u "$(id -u):$(getent group $GAIA_GROUP | cut -d: -f3)" \
    gaiatesting python3 ...
```

or using docker compose (from the `docker` directory):

```sh
docker compose exec -u "$(id -u):$(getent group $GAIA_GROUP | cut -d: -f3)" \
    gaiatesting python3 ...
```

### Checking / fixing permissions

```sh
getfacl /data/gaia_tsf                  # should list default:group:<group name>:rwx
find /data/gaia_tsf ! -group $GAIA_GROUP  # files with a wrong group
```

Files copied in with preserved modes (e.g. `cp -p`, `rsync -a`) may not
get group write; re-run the `chmod`/`setfacl` commands above on them.
